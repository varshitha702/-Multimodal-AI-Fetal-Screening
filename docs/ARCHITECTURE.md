# Architecture

CarmentaAI (Fetal Heart & Health Screening) first identifies what a 2-D fetal ultrasound image shows. A heart view
(thorax / four-chamber) goes to the **heart pipeline**: heart and thorax are segmented by a two-channel U-Net
trained on FOCUS and the cardiothoracic ratio (CTR) is measured. A trans-thalamic head view goes to the **head
pipeline** (standard-plane gate, HC18 U-Net, head circumference, INTERGROWTH-21st centile). Anything else is sent
back for re-acquisition. Both measurements carry a test-time-augmentation uncertainty. A CTG record gives the fetal
heart-rate class (XGBoost + SHAP), and everything is combined, heart first, into a rule-based **Fetal health
summary**. This document covers the system design, key decisions and the diagrams (architecture, routing, heart
pipeline, flowchart, UML use-case, class and sequence diagrams, DFD levels 0 and 1). Diagrams are Mermaid and render
on GitHub; high-resolution versions for the paper are in [`paper_figures/`](paper_figures/).

> Academic research prototype, not a medical device.

## 1. System architecture

```mermaid
flowchart LR
    U([User / researcher]) -->|browser| FE[Next.js frontend<br/>frontend/]
    FE -->|HTTP multipart / JSON<br/>/api/v1/*| API[FastAPI backend<br/>backend/app]
    API --> AN[POST /analyze<br/>heart_routes]
    AN --> RT[ml.routing.route<br/>heart / head / re-acquire]
    RT --> PG[ml.planes.PlaneClassifier<br/>calibrated plane probabilities]
    PG --> PM[(Plane checkpoint<br/>plane_classifier_best.pth)]
    RT --> RC[(Routing threshold<br/>routing_calibration.json)]
    AN --> HS[HeartService]
    HS --> HSG[ml.heart.HeartSegmenter<br/>2-channel U-Net]
    HSG --> HCK[(Heart checkpoint<br/>heart_unet_best.pth)]
    HS --> HTTA[ml.heart.heart_tta<br/>8 passes, CTR +- SD]
    AN --> MS[ModelService<br/>head pipeline]
    MS --> INF[ml.inference.Segmenter<br/>head U-Net]
    INF --> M[(Head checkpoint<br/>hc18_unet_best.pth)]
    MS --> TTA[ml.uncertainty.tta_predict<br/>HC +- SD]
    INF --> GEO[ml.geometry<br/>ellipse fit, Ramanujan HC]
    API --> CTGS[CTGService]
    CTGS --> CTGM[ml.ctg.CTGModel<br/>XGBoost Booster + SHAP]
    CTGM --> CK2[(CTG model<br/>ctg_xgb.json)]
    API --> FUS[ml.fusion.summarize<br/>Fetal health summary R1-R9]
    subgraph Offline heart pipeline - ml/
      FO[(FOCUS<br/>data/raw/FOCUS)] --> FS[focus.py<br/>patient split via FETAL_PLANES_DB]
      FS --> TH[train_heart.py<br/>GPU, AMP]
      TH --> HCK
      HCK --> EH[evaluate_heart.py<br/>Dice, CTR agreement]
    end
    subgraph Offline head and plane pipelines - ml/
      D[(HC18)] --> TR[masks, split, train, evaluate]
      TR --> M
      FP[(FETAL_PLANES_DB)] --> TP[train_planes, evaluate_planes]
      TP --> PM
      PM --> ER[evaluate_routing.py<br/>heart threshold on validation]
      ER --> RC
    end
    subgraph Offline CTG pipeline - ml/
      CD[(UCI CTG.xls)] --> TC[train_ctg.py<br/>LR / RF / XGBoost, SHAP]
      TC --> CK2
    end
```

| Layer | Technology | Owner |
|---|---|---|
| Data pipeline (FOCUS, HC18, FETAL_PLANES_DB) | Python, OpenCV, pandas | Pujari Varshitha |
| Model training and evaluation (heart and head U-Nets, plane classifier, routing logic) | PyTorch 2.5 (CUDA 12.1), EfficientNet-B0 | Nachiketha K G |
| CTG model, tests, documentation | scikit-learn, XGBoost, SHAP, pytest, Playwright | Yashwanth Gowda M N |
| Backend API, routing endpoint, Fetal health summary | FastAPI, Pydantic v2, Uvicorn | Vishwas K |
| Frontend | Next.js 15, TypeScript, Tailwind | Rakshitha V |

## 2. Design decisions

Short records are in [`adr/`](adr/).

1. **Heart first, head as one part** (ADR-0010). Every image is routed before it is measured. The calibrated plane
   classifier (FETAL_PLANES_DB) already has a "Fetal thorax" class, so routing reuses it: TT head plane → head;
   P(thorax) ≥ 0.924 (highest threshold with validation thorax recall ≥ 95 %) → heart; else re-acquire. The user
   can override with an explicit choice.
2. **CTR exactly as FOCUS defines it.** Two-channel U-Net (heart, thorax; one sigmoid each because the heart lies
   inside the thorax), ellipses fitted to both regions at original resolution, CTR = minor-axis ratio. No reference
   range was found in an accessible primary source, so the CTR is never labelled abnormal.
3. **Leakage-safe heart split.** Every FOCUS image is a pixel-identical FETAL_PLANES_DB image, which gives real
   patient IDs; duplicates (one across train/test) were removed and no patient spans two splits.
4. **One shared inference module per model** (`ml/inference.py`, `ml/heart.py`): API, evaluation and scripts call
   the same code, so preprocessing and geometry cannot drift apart.
5. **Fill annotations at original resolution, then resize** (ADR-0001). Fixes the HC18 empty-mask bug; the FOCUS
   loader asserts non-empty masks and the heart inside the thorax for the same reason.
6. **Group-level split for HC18** (ADR-0002), **measure at original resolution** (ADR-0003).
7. **Standard-plane gate before head measurement** (ADR-0006); **TTA uncertainty** with validation thresholds for
   both HC and CTR (ADR-0007).
8. **Clinical context only from a verified standard** (ADR-0005): INTERGROWTH-21st centiles, verified against all
   189 published cells.
9. **CTG branch** (ADR-0008) and **Fetal health summary, heart first** (ADR-0011): rules R1–R9 in three sections
   (Heart → Growth → Image quality); a pathological CTG always escalates; inputs not provided stay "not assessed".
10. **Load models once** in the FastAPI lifespan, run inference in a threadpool; every model is optional at
    runtime (503 for the endpoint that needs a missing one, `unavailable` for the plane check).
11. **Defensive uploads** (415 / 413 / 400 before any model runs) and one error JSON shape.
12. **Multi-page UI** (ADR-0009) with a shared in-memory session; the ultrasound page calls `/analyze` and shows
    the route badge before any result.
13. **Backwards compatible API**: `/predict` (head) and `/screening/summary` keep working beside `/analyze`,
    `/heart/predict` and `/health-summary`.

## 3. Routing: "what is this image?"

```mermaid
flowchart TD
    A([Ultrasound image]) --> B[Plane classifier<br/>EfficientNet-B0, temperature-scaled]
    B --> C{analysis = heart or head<br/>chosen by the user?}
    C -- yes --> X[Use the user's choice<br/>overridden = true, detection kept]
    C -- no, auto --> D{"P(brain) x P(TT given brain)<br/>>= 0.138 ?"}
    D -- yes --> H[Route HEAD]
    D -- no --> E{"P(Fetal thorax) >= 0.924 ?"}
    E -- yes --> T[Route HEART]
    E -- no --> R[Route RE-ACQUIRE<br/>message names the likely view]
    X --> H
    X --> T
```

## 4. Heart pipeline

```mermaid
flowchart LR
    I[Grayscale image] --> P[Resize 384 x 384, /255]
    P --> U[2-channel U-Net<br/>sigmoid heart, sigmoid thorax]
    U --> T[Threshold 0.5 per channel]
    T --> O[Resize each mask to the original size<br/>largest component]
    O --> E[cv2.fitEllipse<br/>heart ellipse, thorax ellipse]
    E --> R[CTR = heart minor axis / thorax minor axis<br/>CTAR = ellipse-area ratio]
    I --> A[8 TTA passes<br/>flip, zoom, gamma, each undone]
    A --> S[CTR per pass -> mean +- SD<br/>heart-mask disagreement]
    S --> F{SD or disagreement above<br/>validation P90?}
    F -- yes --> L[Low reliability, re-scan]
    R --> Q[Quality flags, overlay PNG,<br/>reference range not established]
```

## 5. Flowchart: analysing one image with `/analyze`

```mermaid
flowchart TD
    A([Upload image, optional analysis choice,<br/>pixel spacing and GA for head images]) --> B{Declared type PNG/JPEG?}
    B -- no --> E415[415 Unsupported media type]
    B -- yes --> C{Size <= 10 MB?}
    C -- no --> E413[413 File too large]
    C -- yes --> D{Decodes as PNG/JPEG?}
    D -- no --> E400[400 Invalid image]
    D -- yes --> PC{Plane model and<br/>routing calibration loaded?}
    PC -- no --> CH{User chose heart or head?}
    CH -- no --> RJ[rejected, detected = unavailable]
    PC -- yes --> RT[route: heart / head / rejected]
    CH -- yes --> RT
    RT -- rejected --> RJ2[routing message, heart = head = null]
    RT -- heart --> HM{Heart model loaded?}
    HM -- no --> E503a[503]
    HM -- yes --> HP[Heart pipeline: CTR, CTAR, TTA, flags]
    RT -- head --> MM{Head model loaded?}
    MM -- no --> E503b[503]
    MM -- yes --> GP[Head pipeline: plane check,<br/>HC if spacing, centile if GA, TTA]
    HP --> Z([200 AnalyzeResponse])
    GP --> Z
    RJ --> Z
    RJ2 --> Z
```

## 6. UML: use-case diagram

```mermaid
flowchart LR
    R([Researcher / student])
    T([Team developer])
    subgraph CarmentaAI
      UC1((Upload any ultrasound image))
      UC2((See what the image shows<br/>heart, head or re-acquire))
      UC3((Override the detected route))
      UC4((View heart and thorax, CTR +- SD))
      UC5((View head, HC +- SD, centile))
      UC6((Enter or load a CTG recording))
      UC7((View heart-rate class and SHAP factors))
      UC8((View Fetal health summary, heart first))
      UC9((Print / download report))
      UC10((View model evidence))
      UC11((Train and evaluate models))
      UC12((Call REST API))
    end
    R --- UC1 & UC3 & UC4 & UC5 & UC6 & UC7 & UC8 & UC9 & UC10
    T --- UC11 & UC12
    UC1 -. includes .-> UC2
    UC4 -. includes .-> UC2
    UC5 -. includes .-> UC2
    UC3 -. extends .-> UC2
    UC7 -. includes .-> UC6
    UC8 -. includes .-> UC4
    UC8 -. includes .-> UC7
```

## 7. UML: class diagram (backend and ML core)

```mermaid
classDiagram
    class Settings {
      +Path checkpoint_path
      +Path plane_checkpoint_path
      +Path heart_checkpoint_path
      +Path ctg_model_path
      +str device
    }
    class ModelService {
      +Segmenter segmenter
      +PlaneClassifier planes
      +dict routing_calibration
      +classify(gray) PlaneResult
      +plane_check(gray, override, result) PlaneCheck
      +predict(gray, spacing, ga, override, uncertainty, plane_result) PredictionResponse
    }
    class HeartService {
      +HeartSegmenter segmenter
      +dict calibration
      +predict(gray, uncertainty) HeartPrediction
      +info() dict
    }
    class RouteDecision {
      +str analysis_type
      +str detected
      +bool overridden
      +float p_thorax
      +float tt_probability
      +str message
    }
    class PlaneClassifier {
      +float threshold
      +check(gray) PlaneResult
    }
    class HeartSegmenter {
      +int image_size
      +probability_map(gray) ndarray
      +predict(gray) HeartMeasurement
    }
    class HeartMeasurement {
      +EllipseFit cardiac
      +EllipseFit thorax
      +float ctr
      +float ctar
      +float heart_inside_thorax
    }
    class Segmenter {
      +int image_size
      +predict(gray, pixel_size_mm) Prediction
    }
    class EllipseFit {
      +float semi_major
      +float semi_minor
      +float angle_deg
      +hc_mm(pixel_size_mm) float
    }
    class AnalyzeResponse {
      +Routing routing
      +PlaneCheck plane_check
      +HeartPrediction heart
      +PredictionResponse head
    }
    class CTGService {
      +CTGModel model
      +predict(features) CTGPrediction
      +summary(request) ScreeningSummaryResponse
    }
    class ScreeningSummary {
      +str level
      +list drivers
      +list sections
      +list informational
      +list not_assessed
    }
    ModelService --> PlaneClassifier
    ModelService --> Segmenter
    HeartService --> HeartSegmenter
    HeartSegmenter ..> HeartMeasurement : creates
    HeartMeasurement --> EllipseFit
    Segmenter ..> EllipseFit : fits
    ModelService ..> RouteDecision : route()
    AnalyzeResponse --> HeartPrediction
    AnalyzeResponse --> PredictionResponse
    CTGService ..> ScreeningSummary : summarize()
```

## 8. UML: sequence diagram for `POST /api/v1/analyze`

```mermaid
sequenceDiagram
    actor User
    participant FE as Next.js frontend
    participant R as heart_routes.analyze
    participant IS as image_service
    participant MS as ModelService
    participant RT as ml.routing
    participant HS as HeartService
    User->>FE: drop an image or pick a dataset sample
    FE->>R: POST /api/v1/analyze (multipart, analysis=auto)
    R->>IS: check type, read with size limit, decode (415/413/400)
    IS-->>R: uint8 grayscale array
    R->>MS: classify(gray) in threadpool
    MS-->>R: calibrated plane probabilities, P(TT)
    R->>RT: route(probabilities, P(TT), thresholds, requested)
    RT-->>R: RouteDecision heart / head / rejected
    alt heart
      R->>HS: predict(gray, uncertainty)
      HS-->>R: CTR, CTAR, ellipses, TTA SD, flags, overlay
    else head
      R->>MS: predict(gray, spacing, GA, override, uncertainty, plane result)
      MS-->>R: HC, centile, TTA SD, plane check, overlay
    else rejected
      R->>R: routing message only
    end
    R-->>FE: 200 AnalyzeResponse
    FE-->>User: route badge first, then the heart or head result
    opt user disagrees with the route
      User->>FE: Analyse as heart / head
      FE->>R: POST /api/v1/analyze (analysis=heart or head)
    end
```

### Sequence: CTG recording and Fetal health summary

```mermaid
sequenceDiagram
    actor User
    participant FE as Next.js frontend
    participant CR as ctg_routes
    participant CS as CTGService
    participant CM as CTGModel (XGBoost + SHAP)
    participant FU as ml.fusion
    User->>FE: load one sample recording (A-F, label hidden) or type 21 values
    FE->>CR: POST /api/v1/ctg/predict (JSON)
    CR->>CS: predict(features) after Pydantic validation
    CS->>CM: booster.predict, TreeExplainer
    CM-->>CS: class probabilities, top-5 SHAP factors
    CS-->>FE: CTGPrediction, then the doctors' label is shown for comparison
    FE->>CR: POST /api/v1/health-summary (route, CTR, HC z, reliability, CTG class)
    CR->>FU: summarize (rules R1-R9)
    FU-->>CR: level, sections Heart, Growth, Image quality, not assessed
    CR-->>FE: ScreeningSummaryResponse
    FE-->>User: Fetal health summary, heart first, also in the printed report
```

## 9. Data-flow diagram, level 0 (context)

```mermaid
flowchart LR
    U[User] -- "ultrasound image, optional analysis choice, pixel spacing, GA, CTG features" --> P0(("P0 CarmentaAI system"))
    P0 -- "route, heart CTR +- SD, head HC +- SD and centile, uncertainty maps, CTG class, SHAP, Fetal health summary, report" --> U
    FO[(FOCUS)] -- "four-chamber images, heart and thorax ellipses" --> P0
    DS[(HC18)] -- "head images, outlines, reference HC" --> P0
    FPD[(FETAL_PLANES_DB)] -- "images, plane labels, patient IDs" --> P0
    CTGD[(UCI Cardiotocography)] -- "21 features, NSP labels" --> P0
```

## 10. Data-flow diagram, level 1

```mermaid
flowchart LR
    U[User]
    FO[(D1 FOCUS)]
    HC[(D2 HC18)]
    FPD[(D3 FETAL_PLANES_DB)]
    CTGD[(D4 UCI CTG)]
    SPL[(D5 split CSVs)]
    CK[(D6 checkpoints)]
    CAL[(D7 thresholds: routing, TTA)]
    MET[(D8 metrics JSON / CSV)]

    P1(("P1 Prepare data and splits"))
    P2(("P2 Train models"))
    P3(("P3 Evaluate and calibrate<br/>on validation"))
    P4(("P4 Validate upload"))
    P5(("P5 Route the image"))
    P6(("P6 Heart pipeline"))
    P7(("P7 Head pipeline"))
    P8(("P8 Classify CTG + SHAP"))
    P9(("P9 Fetal health summary<br/>rules R1-R9"))
    P10(("P10 Present results"))

    FO --> P1
    HC --> P1
    FPD --> P1
    CTGD --> P1
    P1 --> SPL
    SPL --> P2
    P2 --> CK
    CK --> P3
    SPL --> P3
    P3 --> CAL
    P3 --> MET
    U -- image --> P4
    P4 -- grayscale --> P5
    CK --> P5
    CAL --> P5
    P5 -- heart --> P6
    P5 -- head --> P7
    CK --> P6
    CK --> P7
    CAL --> P6
    CAL --> P7
    U -- CTG features --> P8
    CK --> P8
    P6 -- CTR, reliability --> P9
    P7 -- HC centile, plane, reliability --> P9
    P8 -- CTG class --> P9
    P6 --> P10
    P7 --> P10
    P8 --> P10
    P9 --> P10
    MET --> P10
    P10 -- route, results, summary, report --> U
```

## 11. Repository layout

```text
ml/         focus, heart, train_heart, evaluate_heart, evaluate_heart_uncertainty (heart);
            routing, evaluate_routing (routing); masks, dataset, split, model, train, evaluate, geometry, inference,
            intergrowth (head); planes, train_planes, evaluate_planes (plane gate); uncertainty,
            evaluate_uncertainty (TTA); ctg, train_ctg (CTG); fusion (Fetal health summary)
backend/    FastAPI app: api/v1 (routes, heart_routes, ctg_routes), core/, schemas/ (prediction, heart, ctg),
            services/ (model_service, heart_service, ctg_service, image_service)
frontend/   Next.js app: src/app (/, /scan, /ctg, /report, /evidence), src/components (landing/, scan/, ctg/,
            report/, evidence/), src/lib (API client, shared session), public/demo (dataset samples)
scripts/    dataset checks, paper figures and tables, UI end-to-end check, demo bundle, launchers
tests/      pytest: ML unit tests (H, R, F, P, Q, C, U, G series) and backend/ API tests (T series)
docs/       this file, API, dataset card, model card, testing, roadmap, ADRs, paper figures and tables, handoff
```
