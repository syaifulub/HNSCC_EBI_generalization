# Data: Electric Bioimpedance H&N Dataset

`Dataset_EBI.csv` is the public dataset released by the investigators of the source study. It is redistributed here unchanged, under its original licence (Creative Commons Attribution 4.0, CC BY 4.0), so that the analyses can be reproduced. Please cite the dataset and the source study when reusing it.

* **Source:** Missale F. *Electric Bioimpedance H&N Dataset*. Mendeley Data, V2, 2022. https://doi.org/10.17632/b9t274zxgz.2
* **Source study:** Carobbio ALC, Cheng Z, Gianiorio T, Missale F, et al. Electric bioimpedance sensing for the detection of head and neck squamous cell carcinoma. *Diagnostics*. 2023;13(14):2453.
* **Ethics:** approved by the Regional Ethics Committee of Liguria (protocol 181/2018); informed consent was obtained by the source investigators. The released data are de-identified.
* **Acquisition:** ex vivo measurements on freshly resected specimens with the SmartProbe needle-based bipolar system, calibrated against 0.4% saline; labels from definitive histopathology.
* **Integrity:** header plus 2,015 data rows, 31 columns, no missing values; MD5 `bf1791411ab8c72ef69ec561e12a4822`.

## Format

Semicolon-separated, with **comma decimal separators** (e.g. `4,719879726`). `code/common.py` converts the numeric columns when loading.

## Columns

| Column | Description | Used in analysis |
|---|---|---|
| `patientID` | patient identifier (43 patients) | grouping only (never a predictor) |
| `Type` | tissue: Cartilage (162), Lymph Node (763), Mucous (525), Muscle (421), Skin (144) | tissue-specific and tissue-aware analyses |
| `Status` | `Pathologic Tissue` (925) or `Healthy Tissue` (1,090) | outcome |
| `X10` … `X100` | electrical conductivity σ at 10, 20, …, 100 kHz, referenced to the saline calibration; units are not reported by the source | predictors |
| `P10` … `P100` | phase angle θ at 10, 20, …, 100 kHz; values exceed π in 10% of rows, so the unit is degrees | predictors |
| `Sex`, `Age` | patient sex and age | not used |
| `Site` | primary tumour site (larynx, oral cavity, skin, hypopharynx, nasal cavity, oropharynx, unknown primary) | descriptive lymph-node analysis only |
| `Tcategory`, `Ncategory`, `Stage`, `Histology` | pathological staging and histology (SCC or carcinoma in situ) | not used |
| `Enrollable` | inclusion flag (all `YES`) | not used |

The identification of `X` as conductivity and `P` as phase angle follows the source study, which reports conductivity σ and phase angle θ, and agrees with the data: `X` increases with frequency (median 3.19 at 10 kHz to 3.96 at 100 kHz), as expected for conductivity in the β-dispersion range, and the phase curve is nearly identical across tissues, which suggests a strong instrument contribution.
