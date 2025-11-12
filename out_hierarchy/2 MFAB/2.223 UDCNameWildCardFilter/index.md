## 2.223 UDCNameWildCardFilter

Enables you to filter the UDCs that must be imported into the planning engine.

You can use a combination of characters, numerals, and wild card characters such as * and ? , to search UDC names and filter those UDCs that must be imported into the planning engine.

- l * : Matches zero or more non-space characters. For example, if this property value is U\_ESP* , all UDCs whose names start with U\_ESP are imported into the planning engine. If only * is specified as the property value, all UDCs defined in the application are imported.
- l ? : Matches exactly one non-space character. For example, if this property value is U\_ESP? , all UDCs whose names start with U\_ESP and have a single character following the U\_ESP string (such as U\_ESP1 , U\_ESPa , and so on) are imported into the planning engine.

