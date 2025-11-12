## 2.29 Example

The calculated item forecast margin (SegResult:ItemFcstMarginSKU) for some of the available SKUs are as follows:

| Item   | Loc   |   ItemFcstMarginSKU |
|--------|-------|---------------------|
| Item1  | Loc1  |             -100855 |
| Item1  | Loc2  |             -211120 |
| Item2  | Loc1  |               96255 |
| Item2  | Loc2  |               99603 |
| Item3  | Loc1  |               83538 |
| Item3  | Loc2  |              103140 |
| Item4  | Loc1  |               98808 |
| Item4  | Loc2  |               59100 |
| Item5  | Loc1  |               80540 |

The rules defined for this range based segmentation run are as follows:

| Rule name   |   Value | Range       |
|-------------|---------|-------------|
| HIGH        |   90000 | < 90000     |
| MEDIUM      |   50000 | 50000-90000 |
| LOW         |   10000 | 10000-50000 |

Based on these rules, the SKUs are classified as follows:

| Item   | Loc   |   ItemFcstMarginSKU | Classification   |
|--------|-------|---------------------|------------------|
| Item1  | Loc1  |             -100855 | Default          |
| Item1  | Loc2  |             -211120 | Default          |
| Item2  | Loc1  |               96255 | HIGH             |
| Item2  | Loc2  |               99603 | HIGH             |
| Item3  | Loc1  |               83538 | MEDIUM           |
| Item3  | Loc2  |              103140 | HIGH             |
| Item4  | Loc1  |               98808 | HIGH             |
| Item4  | Loc2  |               59100 | MEDIUM           |
| Item5  | Loc1  |               80540 | MEDIUM           |

