# Data sources and attribution

The project uses three publicly available datasets. Raw data is downloaded separately and is not redistributed in this repository.

| Dataset | Original source | Licence (as documented by the source project) | Attribution |
| --- | --- | --- | --- |
| SkillCraft1 Master Table | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/272/skillcraft1%2Bmaster%2Btable%2Bdataset), [DOI: 10.24432/C5161N](https://doi.org/10.24432/C5161N) | CC BY 4.0 | Thompson, Blair, Chen and Henrey (2013) |
| Dota2 Games Results | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/367/dota2%2Bgames%2Bresults), [DOI: 10.24432/C5W593](https://doi.org/10.24432/C5W593) | CC BY 4.0 | Tridgell (2016) |
| Quick, Draw! | [Google Creative Lab, Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset) | CC BY 4.0 | Google, Inc. |

## Transformations

- SkillCraft1: interpreted `?` as missing values; excluded the identifier and three incomplete demographic columns; retained 15 numerical gameplay features and all 3,395 observations; applied model-specific feature transformations.
- Dota2: labelled input columns, validated hero encodings and team sizes, encoded the binary target and match metadata, and compared signed versus team-separated hero representations.
- Quick, Draw!: selected eight categories, sampled 3,000 images per category with seed 42, normalised grayscale pixel values and produced an 80/10/10 stratified split in a compressed NumPy archive.

## Related reading

- Thompson, J.J., Blair, M.R., Chen, L. and Henrey, A.J. (2013). *Video Game Telemetry as a Critical Tool in the Study of Complex Skill Learning*. PLOS ONE, 8(9), e75129. [DOI](https://doi.org/10.1371/journal.pone.0075129).
- Ha, D. and Eck, D. (2017). *A Neural Representation of Sketch Drawings*. [arXiv:1704.03477](https://arxiv.org/abs/1704.03477).

Review the linked providers' current licence terms and attribution requirements before redistributing or reusing any dataset.
