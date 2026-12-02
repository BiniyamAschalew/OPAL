# Citation data

OPAL uses the Citation benchmark distributed by
[PyGDA](https://github.com/pygda-team/pygda), which adopts the three citation
networks (ACMv9, Citationv1, DBLPv7) from the
[ASN paper](https://arxiv.org/abs/2103.13355). The raw files are available from
PyGDA's [Google Drive folder](https://drive.google.com/drive/folders/1ntNt3qHE4p9Us8Re9tZDaB-tdtqwV8AX?usp=share_link).
They are not redistributed in this repository.

The default experiment (Citationv1 → ACMv9) needs only two domains. Place the
files as follows:

```text
dataset/
├── Citationv1/
│   └── raw/
│       ├── Citationv1_docs.txt       # node features, comma-separated
│       ├── Citationv1_edgelist.txt   # one "u,v" edge per line
│       └── Citationv1_labels.txt     # one integer label per line
├── ACMv9/
│   └── raw/
│       ├── ACMv9_docs.txt
│       ├── ACMv9_edgelist.txt
│       └── ACMv9_labels.txt
└── DBLPv7/                           # optional, for transfers involving DBLPv7
    └── raw/ ...
```
