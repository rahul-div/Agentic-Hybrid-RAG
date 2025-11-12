## 0.192 Import data

Use the Flexible Editor import utility to import data into your database using the user interface. Review Data import requirements before you start.

1. Select one of the following:
2. l Utilities &gt; Flexible Editor Import from the Directory.
3. l More Actions &gt; Import on any Flexible Editor page
2. If you have accessed Import from the Directory , select the Flexible Editor page that represents the table and columns to import data. If there are no Flexible Editor pages listed, you do not have access to any database tables or to any Flexible Editor pages.

If you accessed Import from a Flexible Editor page, the page name is automatically displayed in the Flexible Editor page field.

3. In the Import file field, specify the name of the import file. Click Browse to select the name of the file you are importing.
4. Select the Skip first row check box to avoid importing the first row of data in the import file

Note : If the first row of the import file contains column headers, and you do not select the Skip first row check box, the following problems occur during the import.

- l The Load file into temp table step will fail with at least one error row (the row containing the column headers).
- l The column headers may erroneously be imported as a row of data and create invalid data in the table.
5. From the drop-down list, select the character that is used to separate the data values in the import file.
6. Select the character that is used to enclose the data values in the import file.

For example, if the separator is a , (comma) and the enclosing character is a " (double quote), then the import file might look like this:

```
SEATL,Seattle SOLEX,"Soletrex -Edinburgh, Scotland"
```

The values will be imported into the LOC table as follows:

- l SEATL: Seattle
- l SOLEX: Soletrex - Edinburgh, Scotland
7. If the table you are importing into supports scenarios, select the appropriate scenario in the Scenario list. Otherwise, select LIVE .
8. Select Update existing records to update the existing records in the database table with the new data. Otherwise, select Keep existing records to maintain your existing data in the database table.

Note : The System administrator can change the default selection for your system in System Properties.

9. Click Done . When the import is complete, the Import Results page is displayed. The successfully processed records are stored in the configured schema tables. The basic log data of the successful and failed records are displayed in the Import Results page.
10. Click Detailed Error Log to download the detailed logs. The log file provides detail on the successful and failed records. In addition, it provides the reason for failure of each record, if any.
11. Click View Error Rows to download the failed records in a .csv file. The .csv file provides details on the failed records. You can use this file to view and correct the record to reimport the data.
12. Change the generation sequence from application to database and follow the steps for better performance of the application
- a. Execute the below statement from WWFMGR
- i. UPDATE MD\_COLUMN\_INFO SET LOGICAL\_DATA\_TYPE\_NAME='INTEGER',SEQ\_ NAME=NULL WHERE TABLE\_NAME=&lt;IMPORTTABLE&gt; AND COLUMN\_ NAME=&lt;IMPORTTABLESEQCOLUMN&gt;
- b. Execute the below statement from SCPOMGR
- a. ALTER TABLE &lt;IMPORTTABLE&gt; MODIFY &lt;IMPORTTABLESEQCOLUMN&gt; NUMBER (38,0) DEFAULT ON NULL &lt;IMPORTTABLESEQCOLUMN&gt;.NEXTVAL NOT NULL ENABLE;
- c. After executing the above steps, stop the application server.
- d. Run the enroll\_app\_schema
- e. Start the application.

Note : The import process does not update the columns for which the Allow Updates is not selected in the Data Model Manager page. That is, it does not honor the nonupdatable columns.

