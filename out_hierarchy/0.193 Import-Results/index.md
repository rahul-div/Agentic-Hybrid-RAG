## 0.193 Import Results

Use this page to view the success or failure of each step in the import process. The following information is displayed:

- l Step 1 - Temp table creation : The import process creates a temporary table to hold the import data. This step may fail if you have insufficient disk space.
- l Step 2 - Load file into temp table: The system loads the data in the import file into the temporary table created in Step 1.
- o Attempted Rows: Indicates the number of rows that the import process tried to load into the temporary table.
- o Errors : Indicates the number of rows that failed in Step 2.
- l Step 3 - Merge temp table into actual tables : Data loaded from the import file into the temporary table is merged into the actual database table.
- o Attempted Rows : Indicates the number of rows that the import process tried to merge into the actual table.
- o Errors : Indicates the number of rows that failed in Step 3.
- l Detailed Error Log : Click the button to download the log file to view the successful and failed records with a reason for failure of each record, if any.
- l View Error Rows : Click the button to download the .csv file to view the failed records.

