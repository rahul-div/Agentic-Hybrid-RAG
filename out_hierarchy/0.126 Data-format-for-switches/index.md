## 0.126 Data format for switches

Use the Data Format group box to change data format properties for columns with the data type of switch. A switch is a boolean value that can have two meanings: Yes or No (or True or False). The values that you select determines the single character is displayed or exported to mean Yes or No.

| If you select this value for Switch   | "Yes" is displayed and exported as:   | "No" is displayed and exported as:   |
|---------------------------------------|---------------------------------------|--------------------------------------|
| Y (Yes)                               | Y                                     | N                                    |

| If you select this value for Switch   | "Yes" is displayed and exported as:   | "No" is displayed and exported as:   |
|---------------------------------------|---------------------------------------|--------------------------------------|
| N (No)                                | Y                                     | N                                    |
| 1 (True/On)                           | 1                                     | 0                                    |
| 0 (False/Off)                         | 1                                     | 0                                    |
| Selected (True/On)                    | True                                  | False                                |
| Unselected (False/Off)                | True                                  | False                                |

When you import, the values in the import file must be consistent with the value format you specify for the switch column. Therefore, if you choose either the Y or N format, you must use the values "Y" or "N" in your import file. If you specify either the 1 or 0 format, you must use "1" or "0" in your import file. If you specify either the selected or unselected format, you must use the values "True" or "False" in your import file.

