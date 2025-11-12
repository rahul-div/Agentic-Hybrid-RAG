## 0.149 Copy multiple rows

To copy multiple rows of data that contain at least one primary key value in common, you must change at least one primary key column. The data you want to copy cannot be aggregated or use time allocation.

1. Select each row of data that you want to copy. If no row is selected, all rows are used.
2. On the toolbar, click Copy Multiple The Copy Multiple Rows page is displayed.
3. Select one of the following Commit options:
4. l Commit all possible : Commits any changes you make successfully to the database.
5. l Commit if all are successful : Commits changes only if all the changes you want to make are successful.
4. Select one of the following Update options:
7. l Update existing records : Overwrites old data with new one.
8. l Keep existing records: Adds new data, without deleting the previous one.

The Copy From area displays the primary keys for the rows that you selected to copy.

5. Click a value to display the Multiple Values dialog box. This window lists all the values for this primary key for the rows you selected.

The Copy To area displays all the primary key values and required fields. You can edit primary key columns if they have identical values. For example, if you are copying three items that exist at

ATL, location is an identical primary key for these three items. You could change it to another value or values, such as DENVR, LA, and DC. However, if the values of the primary keys differ, you cannot make changes.

You can also edit the other columns in the Copy To area. Initially, for all required fields and all fields displayed in the userview, the system displays the message "Use original values" to indicate that the system supplies the values if you do not change this field. However, you can overwrite this message with a value if you want to change it.

For example, when you select the following two rows to copy on a Flexible Editor page:

| DmdUnit     | Loc   | Model         | Disc    |
|-------------|-------|---------------|---------|
| 123-456-789 | ATL   | Model_Fourier | 5/16/03 |
| 125-456-789 | ATL   | Model_Fourier | 5/31/03 |

Disc displays "Use original values" on the Copy Multiple Rows page. If you accept that option and change the Loc to Denver and St. Louis, the new rows you add to the database are:

| DmdUnit     | Loc       | Model         | Disc    |
|-------------|-----------|---------------|---------|
| 123-456-789 | Denver    | Model_Fourier | 5/16/03 |
| 123-456-789 | St. Louis | Model_Fourier | 5/16/03 |
| 125-456-789 | Denver    | Model_Fourier | 5/31/03 |
| 125-456-789 | St. Louis | Model_Fourier | 5/31/03 |

The system retains the original Disc date associated with each DmdUnit.

If you enter invalid information, a field turns red.

6. Click Done . The Process Status page is displayed. After the process is completed, the Copy Results page is displayed.

