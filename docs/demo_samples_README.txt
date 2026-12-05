CarmentaAI demo samples (real dataset images; each gives a different result)
=========================================================================

Start the app with start_carmentaai.bat, open "Ultrasound", drop an image (or use "Or try a dataset image"), press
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

Sources: FOCUS (Zenodo 14597550, CC BY 4.0), HC18 (Zenodo 1327317, CC BY 4.0), FETAL_PLANES_DB (Zenodo 3904280, CC BY 4.0),
UCI Cardiotocography. Research prototype, not a medical device.
