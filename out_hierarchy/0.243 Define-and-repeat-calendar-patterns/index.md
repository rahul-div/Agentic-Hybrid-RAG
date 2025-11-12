## 0.243 Define and repeat calendar patterns

Most calendars define a pattern of time buckets, such as 16 hours open and 8 hours closed, then repeat that pattern. For the following type 9 (Production) calendar the data row values displayed define a pattern of five days open and two days closed:

| Eff              | Opt        | Repeat   |
|------------------|------------|----------|
| 01/06/2003 00:00 | 2 (Open)   | -        |
| 01/11/2003 00:00 | 1 (Closed) | -        |
| 01/13/1990 00:00 | 2 (Open)   | -        |
| 01/18/1990 00:00 | 1 (Closed) | -        |

You can continue adding rows to this calendar to repeat this pattern every week, but that is unnecessary. Instead, with the Opt value set to 5 (Repeat), specify a value in the Repeat column to repeat the established pattern indefinitely.

| Eff              | Opt        | Repeat   |
|------------------|------------|----------|
| 01/06/2003 00:00 | 2 (Open)   | -        |
| 01/11/2003 00:00 | 1 (Closed) | -        |
| 01/13/2003 00:00 | 5 (Repeat) | 7D       |

The three rows in this table define an open time bucket beginning on 1/6 and ending on 1/11, and a closed time bucket beginning on 1/11 and ending on 1/13. The Repeat option in the third row instructs the calendar to repeat the preceding pattern indefinitely. The value of 7 days in the Repeat column repeats: the pattern from the preceding 7 days. The first row in a calendar should not be defined as a repeat.

To change this calendar so it is open on Saturday, beginning on July 12, 2003, refer to the following example:

| Eff              | Opt        | Repeat   |
|------------------|------------|----------|
| 01/06/2003 00:00 | 2 (Open)   | -        |
| 01/11/2003 00:00 | 1 (Closed) | -        |
| 01/13/2003 00:00 | 5 (Repeat) | 7D       |
| 07/12/2003 00:00 | 2 (Open)   | -        |
| 07/13/2003 00:00 | 5 (Repeat) | 7D       |

In this example, a row has been added for the first Saturday when you want the calendar to be open (7/12/2003). Another row has been added to repeat the preceding 7-day pattern, beginning on Sunday, July 13. In effect, the pattern now runs from Sunday through Saturday, instead of Monday through Sunday as before.

