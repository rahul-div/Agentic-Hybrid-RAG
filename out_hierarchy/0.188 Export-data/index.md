## 0.188 Export data

1. Select one of the following:
2. l More Actions &gt; Export on an application or Flexible Editor page
3. l Utilities &gt; Flexible Editor Export from Directory Manager

Note : By default, the Flexible Editor Export link is not available in Solution Navigation . However, you can add the Flexible Editor Export link through Manage Favorites or Manage Navigation .

The Flexible Editor Export page is displayed. This page may not contain all the options in the following steps, depending on whether you are exporting from an application or Flexible Editor page.

Note : When you launch export from a Flexible Editor page, all rows included in the search are exported, regardless of whether or not they are displayed on the current page. Also, on a Flexible Editor page, export does not use your selection. It exports all the data.

2. If you accessed Export from the Directory , select the Flexible Editor page that contains the table and columns to export data. You must have read access to the appropriate Flexible Editor page to export it.

Note : Exporting data through the Directory ( Utilities &gt; Flexible Editor Export ) does not support prompted searches. However, exporting data directly from a Flexible Editor page or running export through batch supports prompted and multiple searches.

3. To export the column names as well as the data, select the Include column headers check box. If paging is turned on in the Flexible Editor, the column headers are ignored.

Note : If you select the Include Column Headers check box, the following problems occur during a subsequent import of this exported file, if you deselect the Skip first row check box during the import:

- l The Load file into temp table step fails with at least one Errored Row (the row containing the column headers).
- l The column headers may erroneously be imported as a row of data and create invalid data in the table.
4. If the Flexible Editor has a sequence column as its primary key, the Include sequence column check box is displayed. Select this check box to include the sequence column in the export file.
5. To export the row names as well as the data, select the Include row headers check box.
6. Select the exported file's separator from the drop-down list.

7. From the drop-down list, select the character that is used to enclose the data values in the export file. For example, if the separator value is a comma (,) and the Enclosing Character is "(double quote), the following columns in the LOC table:
2. l SEATL : Seattle
3. l SOLEX : Soletrex - Edinburgh, Scotland

exports as:

SEATL,Seattle

SOLEX,"Soletrex - Edinburgh, Scotland"

8. If you accessed Export from the Directory , the Search list displays the saved searches based on the same table and column. Select a search that contains the data to export. Prompted searches are not displayed in the Search list.

If you accessed Export from a Flexible Editor page, the system applies the search from the Flexible Editor page. When you launch Export from a Flexible Editor page, all the rows included in the search are exported, regardless of whether they are displayed on the current page.

9. If scenarios are supported, select the appropriate Scenario from the drop-down list. Otherwise, select LIVE .
10. Click Done . When the export is complete, the export file is generated and the Export Results page is displayed. See View export results.
11. Click Download Export File to download and save the exported file.

Note : The export result file is created on the server and is available for download. This file is created in the directory webworks/config/bin .

