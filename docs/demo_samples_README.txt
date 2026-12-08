CarmentaAI demo samples (real dataset images; each gives a different result)
=========================================================================

Start the app with start_carmentaai.bat (first run: internet, 10-20 min; later runs: under a minute, offline).

PART A - PREGNANCY MONITOR (heart first, the main demo; about 3 minutes)
-----------------------------------------------------------------------
Four fictional demo pregnancies are created on the first start, built from public datasets ("demo data").
1. Home page: a real CTU-UHB 1004 trace draws itself; scroll the week 12 / 20 / 32 / 40 chapters.
2. "Open the pregnancy monitor" -> log in as Doctor (demo roles, not real authentication).
   Dashboard order: Demo B (Urgent), C and D (Review), A (no open alert).
3. Open Demo D: timeline shows the fetal heart rate falling 156 -> 127 bpm (alert A6) and a small head
   (HC centile 1.3, alert A9). "Show as table" gives the numbers.
4. "New visit" (heart first). Use the "Try a sample" buttons, or the files in demo_samples\pregnancy:
   step 1 CTG trace        ctg_CTU-UHB_1007_stage1.csv      -> FIGO 2015 pathological (1004 -> normal)
   step 2 heartbeat        heartbeat_Matonia_B1_05_60s.csv  -> FHR about 143 bpm, window coverage shown
                           heartsound_SUFHSDB_f1.wav        -> about 151 bpm (heart sounds: experimental)
   step 3 heart ultrasound FOCUS test 008 (0_HEART_typical) -> routed HEART, area ratio + CTR stored
   step 4 maternal vitals  "Fill example B"                 -> high risk with the three explaining factors
   step 5 head ultrasound  HC18 544 (1_PASS_544_HC.png)      -> HC with centile for the visit's GA
   Summary: Urgent A1 (pathological CTG) first. Acknowledge it.
5. "Parent view": plain sentences only, no numbers or diagnoses.
6. To start the demo data fresh again: close both windows, delete data\carmentaai.db, run start_carmentaai.bat.

PART B - SINGLE-IMAGE WORKSTATION
---------------------------------
Open "Ultrasound", drop an image (or use "Or try a dataset image"), press
"Analyse image". The system first decides what the image shows: HEART, HEAD or RE-ACQUIRE.
For HC18 images the pixel spacing fills in automatically (matched by file content).

File                                  What to enter            Expected result
------------------------------------  -----------------------  ---------------------------------------------
0_HEART_typical_FOCUS_test_008.png    nothing                  Route HEART, CTR 0.461 +/- 0.005
                                                               (reference 0.435), reliability OK
0_HEART_hardest_FOCUS_test_044.png    nothing                  Route HEART, CTR 0.706 (reference 0.461):
                                                               worst test case, "Low: re-scan" flag
1_PASS_544_HC.png                     GA 20 weeks + 0 days     Route HEAD, plane PASS, HC 170.9 +/- 1.6 mm,
                                                               ~42nd centile, reliability OK
2_WARN_withheld_006_HC.png            nothing                  Route RE-ACQUIRE (early-gestation head);
                                                               "Analyse as head" -> HC 67.3 mm
3_PASS_low_reliability_794_HC.png     nothing                  Route HEAD, HC 301.4 +/- 14.2 mm,
                                                               reliability "Low: re-scan"
4_WARN_femur_Patient00647.png         nothing                  Route RE-ACQUIRE: "Looks like fetal femur"

CTG (no images exist in the UCI CTG dataset, only 21 measured numbers per recording):
open "Heart rate", click one of Sample A-F (recordings of held-out test patients), then "Classify CTG".
One recording gives one verdict; the doctors' label is shown after classifying.

Then open "Health summary" for the Fetal health summary (heart first).

Sources: CTU-UHB (PhysioNet, ODC-By 1.0), Matonia et al. 2020 (CC0), SUFHSDB (PhysioNet, ODC-By 1.0), FOCUS (Zenodo 14597550, CC BY 4.0), HC18 (Zenodo 1327317, CC BY 4.0), FETAL_PLANES_DB (Zenodo 3904280, CC BY 4.0),
UCI Cardiotocography. Research prototype, not a medical device.
