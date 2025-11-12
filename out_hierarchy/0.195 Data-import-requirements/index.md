## 0.195 Data import requirements

- l Data can be imported into a single table only.
- l The data domain values should be specified as per the values of the VALUE\_NAME column in the MD\_LIST\_DOMAIN\_VALUE table.
- l The date value should be formatted according to the preference of the date format.
- l The import performs referential integrity checks to validate that the new rows do not refer to non-existent rows in other tables. If the system finds any such rows, it notes them in the Import Results file.
- l The first row of the file should contain the column headers, delimited by a specific separator. The column headers should be in the &lt;Schema\_Name&gt;.&lt;Table\_Name&gt;.&lt;Column\_Name&gt; format. Subsequent rows after the headers should contain the data specified in the same order as the column headers. For example:

```
SCPOWEB.BOM.BOMNUM,SCPOWEB.BOM.EFF,SCPOWEB.BOM.ITEM,SCPOWEB.BOM.LOC,SC POWEB.BOM.OFFSET,SCPOWEB.BOM.SUBORD,SCPOWEB.BOM.DRAWQTY 10,01/01/70,200-08-199,CHI,0D0H0M,200-00-000,1.5 11,01/01/70,200-08-199,CHI,0D0H0M,200-00-000,12.54
```

