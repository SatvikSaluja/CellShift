# CellShift

**How well can a model predict drug response when it encounters a new cell line or drug?**

CellShift compares predictions with measured drug sensitivity in cancer cell lines. A separate single-cell study asks whether the model can flag unreliable gene-expression predictions before seeing the answer.

On GDSC2, kernel regression reduced prediction error (RMSE) by **14.2% for unseen pairs** of familiar drugs and cell lines and **5.5% for new cell lines** versus annotated ridge. These averages cover ten overlapping splits.

With revised weights for unseen drugs, RMSE fell **2.5%** versus ridge, shrinking to a **0.4%** advantage when the cell line was also new. On a separate screen, GDSC1, ridge still won when both were new. Only nine unseen lines qualified.

**[Explore the detailed results →](https://satviksaluja.github.io/CellShift/evidence/)** · [Separate screen and failure analysis](https://satviksaluja.github.io/CellShift/evidence/#transfer)

[Methods and reproduction instructions](RESEARCH.md) · [Eight-page report](docs/evidence/CellShift.pdf) · [Single-cell failure atlas](https://satviksaluja.github.io/CellShift/sciplex3.html#atlas)
