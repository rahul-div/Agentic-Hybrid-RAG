## 0.187 Data export requirements

- l A custom instance of a Flexible Editor page must exist that contains the data to export. See Add Directory entries for information on creating custom pages.

- l The data is exported in the same format as the Flexible Editor page. For example, if data is stored in a monthly format, but you are using time allocation to view the data in weekly buckets, the data is exported as weekly values.

Note : The Import/Export tool may cause a loss in data precision. If you are using a Flexible Editor page with a format that does not display all of the significant digits of the actual column values, you will lose the undisplayed information during an export. If you re-import this information, the import updates all of the rows indicated in the file, which would include setting the column values to the truncated values that are in the import file.

For example:

A date column may contain both date and time information, but a Flexible Editor page can only display the date component. If you export and then re-import the values, all of the rows that were exported will have their time components truncated.

- l The Flexible Editor page can include columns from multiple tables and can include merging, aggregation, time allocation, column paging, expressions, horizontal formatting, sorting, and totals. Paging adds a 1 or 2 at the beginning of each line.
- o 1 indicates the paged information
- o 2 indicates a data element

Note : If you use merging, horizontal formatting, or other special setting in the Flexible Editor page when you export the data, you may be unable to directly reimport this data. See Data import requirements for more guidelines.

- l When you create export files, the system builds the data in segments in the memory before it writes it to the export file. The ExportDefaultBatchSize property in the webworks\_config.xml file controls this segment size. Setting the property to a higher value improves performance. However, it also requires more memory. Use this property to optimize your export performance.
- l You can export from a Live or Scenario table.
- l You can export in delimited or fixed-width format.
- l You can export column headers. In delimited format and the fixed-width format, the display names are exported. In fixed-width format, the column header is truncated if the column width is exceeded.
- l Column widths in fixed-width format are determined by the settings in the Flexible Editor page.
- l Sequence columns are displayed as the last columns in the export file.

