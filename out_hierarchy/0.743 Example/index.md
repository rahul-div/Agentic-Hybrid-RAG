## 0.743 Example

| ITEM   | ALTITEM   | LOC   | EFF      | DISC     |
|--------|-----------|-------|----------|----------|
| FG1    | FG2       |       | 1/1/1970 | 1/1/1970 |
| FG2    | FG1       |       | 1/1/1970 | 1/1/1970 |

In this example, there is circular supersession between item A and B at all locations. Hence, if there is a demand for A at any location, DeepTree consumes inventory of A and then inventory of B and then creates new supply for A.

- l Multiple circular relationship: The AltItemPriority column is used to define the sequence in which excess inventory should be consumed if there are multiple supply items that are available to meet the demand for a product. Specify this value only if you are modeling a many-to-one Supersession scenario (many alternates to one primary).

| ITEM   | ALTITEM   | LOC   | EFF      | DISC     |   ALTITEMPRIORITY |
|--------|-----------|-------|----------|----------|-------------------|
| C      | B         |       | 1/1/1970 | 1/1/1970 |                 1 |
| B      | C         |       | 1/1/1970 | 1/1/1970 |                 1 |
| C      | A         |       | 1/1/1970 | 1/1/1970 |                 2 |
| A      | C         |       | 1/1/1970 | 1/1/1970 |                 2 |

In the above example, C is a primary item and A, B are Alternate items. If multiple alternate items are used to fulfill the demand of the primary item then there will be multiple transition relationships defined to meet the demand for C. In other words, you can meet the demand for C with the supply of A or B. While planning C, if supplies of multiple AltItems (A and B) are available to meet the demand of C then application selects the supply of the AltItem with the higher AltItem priority. A value of 1 signifies the highest priority and higher values are of lower priority.

- l Subordinate Supersession, to use the obsolete or circular supersession at subordinate level, configure the Supersession: DmdUsageRule to either 1 (all demand) or 2 (independent demand only), depending on your business needs. To use the old item in place of the new item, set BOM: SupersedeSw as 1 and ensure that Supersession: DmdUsageRule is set as 1 (all demand).

If you do not want to use the old item in place of the new item, set BOM: SupersedeSw as 0 or Supersession: DmdUsageRule as 2 (independent demand). This configuration does not allow for distribution demands to be substitutable.

If circular relationship is defined between new item subordinate and old item subordinate, inventory of the new item subordinate should be consumed first then the old subordinate item should be consumed to satisfy the dependent demand of the new item subordinate before creating a new replenishment of the new subordinate.

- l Nested substitute is not supported by DeepTree. For example, if there are three finished goods FG1, FG2, and FG3. FG2 is substitute for FG1 and FG3 is substitute for FG2, the demand on FG1 is not satisfied from FG3.

| ITEM   | ALTITEM   | LOC   | EFF      | DISC     |
|--------|-----------|-------|----------|----------|
| FG1    | FG2       |       | 1/1/1970 | 1/1/1970 |
| FG2    | FG3       |       | 1/1/1970 | 1/1/1970 |
| FG3    | FG1       |       | 1/1/1970 | 1/1/1970 |

