## 0.191 Data import requirements

Note : The data domain values have to be formatted according to the preference of domain names.

- l You can only import into a single table.
- l A custom instance of the Flexible Editor page must exist for each table to import. See Add Directory entries for information on creating custom pages.
- l The Flexible Editor page should list the columns in the order to import data.
- l The Flexible Editor page must contain all of the primary and required key columns for the table into which you are importing.
- l If you have a sequence column, insert it as the last column in the import file to import the file successfully. An import fails when the import file has a blank value for the sequence column. To create a new row, add -1.

Note : Sequence columns are not displayed in Flexible Editor.

- l The Flexible Editor page you are importing into should not use merging, column paging, or time allocation.
- l The import performs referential integrity checks to validate that the new rows do not refer to non-existent rows in other tables. If the system finds any such rows, it notes them in the Import Results file.
- l The import file must contain ASCII text with a delimiter between fields. It does not need to have a .csv file extension.
- l To import a Microsoft Excel file, you must first save the file using the Save As a CSV (Comma Separated Values) file type option.

- l If you are importing DmdUnit, DmdGroup, Loc, Item, or ID primary keys, these fields must be entered in all upper-case letters.

See the Platform Installation/Administration Guide for formatting instructions for the input file.

Note : If data already exists in the tables and columns specified in the Flexible Editor page, the data will be overwritten when you import new data.

