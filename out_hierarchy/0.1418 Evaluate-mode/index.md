## 0.1418 Evaluate mode

When you run the Optimize Production Changeover process in evaluate mode, the process evaluates the ResLoadDetail (load details on Resources) and provides information on the production families that are loaded on a resource on a particular date. It also provides an estimation on the changeover capacity loss you incur without optimizing (Optimizing - grouping ResLoadDetail based on the production family) the resource loads.

Example 1

The production family details are as follows:

| ProductionFamily   | Item   | Loc   |
|--------------------|--------|-------|
| F1                 | S1     | Phil  |
| F1                 | S11    | Phil  |
| F2                 | S2     | Phil  |
| F2                 | S22    | Phil  |
| F3                 | S3     | Phil  |
| F3                 | S33    | Phil  |

The changeover loss for production families for a particular resource are as follows:

Load

| FromFamily   | ToFamily   | Resource   |   CapacityLoss |
|--------------|------------|------------|----------------|
| ?            | F1         | Res        |              0 |
| F1           | F2         | Res        |           1000 |
| F2           | F1         | Res        |            600 |
| F1           | F3         | Res        |            300 |
| F3           | F2         | Res        |            400 |
| F2           | F3         | Res        |            500 |

The load details on the resource Res are as follows:

| Date   | 3/3   | 3/3   | 3/3   | 3/3   | 3/4   | 3/4   | 3/4   | 3/4   |
|--------|-------|-------|-------|-------|-------|-------|-------|-------|
| Family | F1    | F2    | F2    | F1    | F1    | F3    | F3    | F2    |
| SKU    | S1    | S2    | S22   | S11   | S1    | S3    | S33   | S2    |

The changeover loss for these resource loads are as follows:

| Day   | FromFamily   | ToFamily                       | CapacityLoss   | Total Capacity Loss   |
|-------|--------------|--------------------------------|----------------|-----------------------|
| 3/3   | ?            | F1                             | 0              |                       |
| 3/3   | F1           | F2                             | 1000           |                       |
| 3/3   | F2           | F1                             | 600            |                       |
| 3/3   |              |                                |                | 1600                  |
| 3/3   | F1           | F3                             | 300            |                       |
| 3/4   | F3           | F2                             | 400            |                       |
| 3/4   |              |                                |                | 700                   |
|       |              | Total changeover capacity loss |                | 2300                  |

In this example, the changeover capacity loss on 3/3 is 1600, 3/4 is 700, and the total capacity loss is 2300. This loss can be considerably reduced by grouping the resource loads based on their production family. This can be done by running the Optimize Production Changeover process in the optimize mode. See Example 2.

