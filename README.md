# CellShift

**When can we trust a prediction of cell response?**

[**Explore single-cell results →**](https://satviksaluja.github.io/CellShift/study/)

On sci-Plex3 and Open Problems, we tested whether a model can anticipate large errors in predicted gene-expression changes. On the original Open Problems split, a PCA-based risk score flagged 22 of 71 held-out pairs and caught **20 of 23 large errors**. A simpler regression still achieved lower average prediction error.

[**Explore drug sensitivity and cross-screen results →**](https://satviksaluja.github.io/CellShift/evidence/)

In a separate GDSC2 viability benchmark, kernel regression lowered RMSE by **14.2% versus annotated ridge** for unseen combinations of familiar cell lines and drugs across ten overlapping splits. When both were unseen, errors in each drug’s average response accounted for roughly half the squared error. Revised weights were evaluated on the same splits. The exploratory GDSC1 comparison shares 961 cell lines with GDSC2.

[Methods and reproduction instructions](RESEARCH.md) · [Eight-page report](docs/evidence/CellShift.pdf) · [Single-cell failure atlas](https://satviksaluja.github.io/CellShift/sciplex3.html#atlas)
