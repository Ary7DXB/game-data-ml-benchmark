# Dataset setup

Raw datasets and processed arrays are excluded from Git.

From the original datasets listed in [DATA_SOURCES.md](../DATA_SOURCES.md), obtain the following files:

| Dataset | Required local file |
| --- | --- |
| SkillCraft1 | `data/SkillCraft1_Dataset.csv` |
| Dota2 Games Results | `data/dota2Train.csv` and `data/dota2Test.csv` |
| Google Quick, Draw! | Generated automatically by notebook 03 |

Extract the two UCI dataset downloads if supplied as archives, then place the CSVs at the indicated paths.

Run [03_QuickDraw_Classical_MLP.ipynb](../notebooks/03_QuickDraw_Classical_MLP.ipynb) from the `notebooks/` directory to download eight official Quick, Draw! bitmap files into `data/quickdraw/` and generate `data/quickdraw/quickdraw_8class_processed.npz`.

The compressed archive stores the train, validation and test image/label arrays and category order. All subsequent Quick, Draw! notebooks reuse this dataset.
