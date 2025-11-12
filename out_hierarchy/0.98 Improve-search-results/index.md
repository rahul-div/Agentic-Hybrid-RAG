## 0.98 Improve search results

Define the search as specifically as possible to ensure good performance.

To apply a search to a Flexible Editor page, the table on which the Flexible Editor page is based must be joined to the table that is the focus of the search. For example, if you have a Flexible Editor page based on the DFU table with the DmdUnit, DmdGroup, Loc, and Model columns selected, and you apply a search containing the following criteria:

- l LOC.LOC = 'ATL'

The SQL query that the Flexible Editor page runs is:

- l SELECT DFU.DMDUNIT, DFU.DMDGROUP, DFU.LOC, DFU.MODEL l FROM DFU, LOC l WHERE DFU.LOC = LOC.LOC l AND LOC.LOC = 'ATL'

The DFU and Loc tables are joined by the common Loc column. Therefore, the search is applied properly.

However, it is possible to define a search where the tables are not properly joined. For example, if you create a search based on the Fcst table and apply it to a Flexible Editor page based on the Hist table, the search yields inaccurate results because the keys used to join the tables are not the set of columns that form the full primary key of either table. Fcst has a primary key made up of the DmdUnit, DmdGroup, Loc, StartDate, Type, and FcstID columns, while the Hist table primary key is made up of the DmdUnit, DmdGroup, Loc, HistStream, StartDate, and Event columns. The only columns that are available to join on are the DmdUnit, DmdGroup, and Loc columns, thus resulting in multiple rows being presented.

- l Assign meaningful names to searches so that it is obvious on which table the search is based. For example, naming a search "DFUs in FCST table" indicates that it is based on the Fcst table and not the DFU table.
- l Create searches based on tables that define primary keys (for example, Loc, DmdUnit, Item, Model, DFU, and so on). This ensures that table joins are direct and helps eliminate duplication of data that can otherwise occur in the search.
- l When you define criteria, use searches based on a single table to return faster results. The more tables in the search, the slower the query.

