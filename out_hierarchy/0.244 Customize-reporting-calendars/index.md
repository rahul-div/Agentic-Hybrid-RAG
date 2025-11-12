## 0.244 Customize reporting calendars

Applications use reporting calendars (type 3) to determine the size of time buckets in which timedependent data is reported and displayed. For example, the Weeks calendar consists of 7-day time buckets that begin at 12:00 a.m. on Monday. This pattern continues indefinitely. The following example shows the default values for the Weeks calendar:

|            | Opt        | Repeat   |
|------------|------------|----------|
| 01/06/2003 | 5 (Repeat) | 7D       |

You can prefer to have weekly buckets that begin on Sunday. To achieve that, change Eff to a Sunday:

|            | Opt        | Repeat   |
|------------|------------|----------|
| 01/05/2003 | 5 (Repeat) | 7D       |

After using this Weeks calendar for several years, you can decide to change to weeks beginning on Monday instead of Sunday. The files contain a number of reports whose time buckets start on Sunday, you want to change only the future time buckets. You can do that by creating a repeat period first with calendar starting from Sunday. Now to change future time buckets for weeks create a repeat period starting from Monday.

| Eff        | Opt           | Repeat   |
|------------|---------------|----------|
| 01/05/2003 | 6 (Reporting) | -        |
| 01/12/2003 | 5 (Repeat)    | 7D       |
| 07/12/2004 | 6 (Reporting) | -        |
| 07/19/2004 | 5 (Repeat)    | 7D       |

However, this means that the last week that begins on Sunday is one day long. To make that week eight days long instead, do the following:

| Eff        | Opt           | Repeat   |
|------------|---------------|----------|
| 01/05/2003 | 6 (Reporting) | -        |
| 01/12/2003 | 5 (Repeat)    | 7D       |
| 07/04/2004 | 6 (Reporting) | -        |
| 07/12/2004 | 6 (Reporting) | -        |
| 07/19/2004 | 5 (Repeat)    | 7D       |

The new row ends the 7-day repeat pattern as of Sunday, July 4. On Monday, July 12, a new 7-day repeat pattern begins.

