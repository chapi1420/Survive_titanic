# Data

`raw/titanic3.csv` contains all **1,309 passengers** of the RMS Titanic (crew not included). The dataset was compiled by Thomas Cason from the *Encyclopedia Titanica* and is published by the Department of Biostatistics at Vanderbilt University:
<https://hbiostat.org/data/repo/titanic3.csv>

It includes the 418 passengers that Kaggle keeps hidden for its leaderboard, so every passenger has a known outcome.

## Columns

| Column | Meaning | Used by the model? |
|---|---|---|
| `pclass` | Ticket class: 1, 2 or 3 | Yes |
| `survived` | 1 = survived, 0 = died | **Target** |
| `name` | Full name, including title (Mr, Mrs, Miss, Master, ...) | The title is extracted |
| `sex` | `female` or `male` | Yes |
| `age` | Age in years (263 missing) | Yes, missing values filled by title |
| `sibsp` | Siblings and spouses aboard | Combined into family size |
| `parch` | Parents and children aboard | Combined into family size |
| `ticket` | Ticket number | Passengers sharing a ticket are grouped |
| `fare` | Ticket price in pounds (1 missing) | Turned into fare per person |
| `cabin` | Cabin number (1,014 missing) | The deck letter is extracted |
| `embarked` | Port: C = Cherbourg, Q = Queenstown, S = Southampton | Yes |
| `boat` | Lifeboat number | **No: leaks the answer** |
| `body` | Body identification number | **No: leaks the answer** |
| `home.dest` | Home and destination | No |

## Why `boat` and `body` are excluded

Both were recorded **after** the sinking. 98% of passengers with a `boat` value survived, and 0% of passengers with a `body` value did. A model that uses them looks almost perfect, but it can't predict anything at boarding time, which is the question this project asks.
