## 0.54 Data format

Use the Data format settings to determine how data is displayed on your system.

- l Number of digits after the decimal: In numbers that include a decimal point, this setting controls the maximum number of digits that are displayed to the right of the decimal. If you enter a number that has more than the maximum number of digits after the decimal, that number is stored in the database and exported. However, when displayed, the number is rounded, using the "half even" rounding method illustrated in the following table. This method is used to achieve more accurate results using numbers that have not been rounded upwards in all cases.

|   Original number |   Maximum digits to right of decimal |   Result after rounding | Explanation                                                                                                                                        |
|-------------------|--------------------------------------|-------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------|
|            7.1234 |                                    3 |                   7.123 | If the value of the first dropped digit (4 in this example) is 4 or less, do not change the value of the last remaining digit (3 in this example). |
|            7.1236 |                                    3 |                   7.124 | If the value of the first dropped digit (6 in this example) is 6 or greater, round the last remaining digit up (3 rounds up to 4).                 |

|   Original number |   Maximum digits to right of decimal |   Result after rounding | Explanation                                                                                                               |
|-------------------|--------------------------------------|-------------------------|---------------------------------------------------------------------------------------------------------------------------|
|            9.2345 |                                    3 |                   9.235 | If the first dropped digit is 5, and it is followed by other dropped digits that are not all zeros, the system rounds the |
|            9.1276 |                                    3 |                   9.128 | last remaining digit up to the next higher number.                                                                        |
|            8.2345 |                                    3 |                   8.234 | If the first dropped digit is 5, and any other dropped digits are zeros, the system rounds                                |
|            8.1275 |                                    3 |                   8.128 | the last remaining digit to the nearest even number. That is,                                                             |
|            8.2345 |                                    3 |                   8.234 | if the last digit is even, it is not changed. If the last digit is odd,                                                   |
|            8.1275 |                                    3 |                   8.128 | it is changed to the next higher digit.                                                                                   |

The maximum number of digits you can add in front of the decimal point is 15 and the maximum number you can add after the decimal point is 10. When you have entered the maximum number of digits, or are close to it, the system may round your entry.

- l Separators: Select the separator format to use in decimals and numbers of 1000 or greater.
- l Use parentheses for negatives : Select this option to display negative numbers surrounded by parentheses.
- l UnderlineLinks : Select this option to underline all the links in the application.
- l Use red for negatives: Select this option to display negative numbers in red.
- l Pad decimals with zeros: Select this option to display decimal numbers padded with zeros.
- o Duration: Select the time components to include:
- n Days, Hours, Minutes
- n Hours, Minutes
- n Minutes
- l Show spaces between duration components: Select this option to display a space between the day, hour, and minute components.
- l Show leading zeros for duration: Select this option to display a 0 for any duration components whose value is 0. For example:
- 30D 0H 0M

- l To display only the duration components that have non-zero values, deselect this option. The result is as follows:

30D

- l Domain name : Select how you want to display data domain values. Some database values are stored as numbers that represent a specific text string. For example, calendar types are stored as number values that represent the different types such as "reporting" or "recommended shipments." The text strings are considered the "display names" for the database values. This setting determines whether the actual database value, display name, or both are displayed when using a Find dialog box. Find dialog boxes are provided throughout the interface when you need to select values from your database.

