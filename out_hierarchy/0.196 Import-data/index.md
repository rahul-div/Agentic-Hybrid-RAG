## 0.196 Import data

1. Open the Generic Data Import UI.
2. In the Import file field, browse the file for import.
3. From the Separated drop-down list, select the character that is used to separate the data values in the import file.
4. From the Enclosing character drop-down list, select the character that is used to enclose the data values in the import file.

The data import process supports the following separators and enclosing characters:

- l , l ; l : l '' l "" l | l ^
- l TAB

For example, if the separator is a , (comma) and the enclosing character is a " (double quote), the import file will look as follows:

```
l SEATL,Seattle l SOLEX,"Soletrex -Edinburgh, Scotland"
```

The values will be imported into the LOC table as follows:

- l
- l SOLEX: Soletrex - Edinburgh, Scotland
5. Select any one of the following options:
- l Update existing records : Updates the existing records in the database with the newly provided record information in the import file.
- l Keep existing records : Maintains your existing data in the database if they match keys with those in the incoming import file.

```
SEATL: Seattle
```

For example, you are importing data using the generic import utility into the Location table. Assume that the existing Location table has pre-existing data in one of the record in the Location table is "Washington", and this record has the value of another property "hasLibrary" as "false". Assume, you are importing location data using the generic import utility, and the import file has a record for the location "Washington" where the "hasPort"

attribute value is set to 'true'. While importing, if you select the Update existing records option, then at the end of a successful import, the value of the "hasLibrary" attribute for the "Washington" location record will be updated to "true". If you select the Keep existing records option during the import, the "hasLibrary" attribute for the "Washington" location record will not be updated, and the "hasLibrary" value will continue as "false".

Note : By default, Keep existing records is selected.

6. Click Done . After a successful upload, the data is picked by SRE Data Import Node for further processing. By default, this node is added to the Basic node pool manager.

When the import process is complete, the Import Results page is displayed. The basic log data of the successful and failed records are displayed on the Import Results page.

7. Click Detailed Error Log to download the log file. The log file provides detail on the successful and failed records. In addition, it provides the reason for failure of each record.
8. Click Error Rows to download the failed records in a .csv file. The .csv file provides details on the failed records. You can use this file to view and correct the record to reimport the data.

Note : The import process does not update the columns for which the Allow Updates option is not selected in the Data Model Manager page. For more information, see the 'Data Model Manager page' section in the Platform Administration OnLine Expert .

