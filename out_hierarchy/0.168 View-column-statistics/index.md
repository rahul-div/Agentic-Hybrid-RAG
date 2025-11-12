## 0.168 View column statistics

Flexible Editor allows you to review basic statistical information about each column in the page. Available statistics include:

- l Average value
- l Maximum value
- l Minimum value
- l Median value
- l Mode
- l Row count
- l Standard deviation
- l Sum
- l Unique (number of unique values in the column)

The statistical information provided for each column depend on the column's datatype:

| Datatype   | Statistic   | Statistic   | Statistic   | Statistic   | Statistic          | Statistic   | Statistic   | Statistic   |
|------------|-------------|-------------|-------------|-------------|--------------------|-------------|-------------|-------------|
|            | Average     | Minimum     | Maximum     | Row count   | Standard deviation | Sum         | Unique      |             |
| TEXT       |             |             |             | Yes         |                    |             | Yes         |             |

| Datatype       | Statistic   | Statistic   | Statistic   | Statistic   | Statistic   | Statistic   | Statistic          | Statistic   | Statistic   |
|----------------|-------------|-------------|-------------|-------------|-------------|-------------|--------------------|-------------|-------------|
| Datatype       | Average     | Minimum     | Maximum     | Median      | Mode        | Row count   | Standard deviation | Sum         | Unique      |
| DATETIM E      |             | Yes         | Yes         | Yes         | Yes         | Yes         |                    |             | Yes         |
| DURATIO N      | Yes         | Yes         | Yes         | Yes         | Yes         | Yes         | Yes                | Yes         | Yes         |
| INTEGER        | Yes         | Yes         | Yes         | Yes         | Yes         | Yes         | Yes                | Yes         | Yes         |
| OPTION_ NUMBER |             | Yes         | Yes         |             | Yes         | Yes         |                    |             | Yes         |
| TIME_ OF_DAY   |             | Yes         | Yes         | Yes         | Yes         | Yes         |                    |             | Yes         |

1. Click More Actions &gt; Statistics . The Statistics page is displayed.
2. Select the columns for which you want to view statistics.
3. Click an option button to specify if zero values should be included in the statistical calculations. If you have a large number of rows without any data, you can exclude zeros to avoid skewing the statistics to be unnecessarily low.
4. Click Done . The View Statistics page displays the appropriate information based on the datatype. The system calculates statistics for every row in the search, not just those currently displayed, unless you have applied column filters (see Filter data by a specific column value), in which case the statistics are only calculated based on the resulting columns.

