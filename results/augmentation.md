Mean test accuracy over 3 random subsets

|   n_original |   no augmentation |   synonyms |   EDA (swap + delete) |   all five operations |
|-------------:|------------------:|-----------:|----------------------:|----------------------:|
|          100 |            0.7314 |     0.7267 |                0.7298 |                0.7294 |
|          250 |            0.7755 |     0.775  |                0.7777 |                0.7779 |
|          500 |            0.8093 |     0.8104 |                0.8085 |                0.8098 |
|         1000 |            0.8383 |     0.8392 |                0.8438 |                0.8416 |

Gain over 'no augmentation' (percentage points)

|   n_original |   synonyms |   EDA (swap + delete) |   all five operations |
|-------------:|-----------:|----------------------:|----------------------:|
|          100 |      -0.47 |                 -0.16 |                 -0.2  |
|          250 |      -0.05 |                  0.22 |                  0.24 |
|          500 |       0.11 |                 -0.08 |                  0.05 |
|         1000 |       0.09 |                  0.55 |                  0.33 |