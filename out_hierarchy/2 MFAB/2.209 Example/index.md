## 2.209 Example

- l A calendar with the following pattern is defined:
- l Start date: 3/4/2013 (Monday)

- l End date: 3/12/2013
- l Pattern: Weekdays
- l Capacity: 10

If CalZeroEntriesSw is On , zero entries are allowed and the production capacity calendar values are as follows:

- l 10 for 3/4/2013 - 3/5/2013
- l 10 for 3/5/2013 - 3/6/2013
- l 10 for 3/6/2013 - 3/7/2013
- l 10 for 3/7/2013 - 3/8/2013
- l 10 for 3/8/2013 - 3/9/2013
- l 0 for 3/9/2013 - 3/10/2013 (Weekend)
- l 0 for 3/10/2013 - 3/11/2013 (Weekend)
- l 10 for 3/11/2013 - 3/12/2013

If CalZeroEntriesSw is Off , the production capacity calendar values are as follows:

- l 10 for 3/4/2013 - 3/5/2013
- l 10 for 3/5/2013 - 3/6/2013
- l 10 for 3/6/2013 - 3/7/2013
- l 10 for 3/7/2013 - 3/8/2013
- l 10 for 3/8/2013 - 3/11/2013 (A time bucket is created and the capacity is distributed over this bucket)
- l 10 for 3/11/2013 - 3/12/2013

