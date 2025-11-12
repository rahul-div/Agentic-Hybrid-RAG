## 0.102 When using wildcards, remember the following:

- l * is only valid when used alone in search criteria. It cannot be combined with any other characters, because the search returns an empty answer set.
- l Do not use the LIKE operator or wildcard characters with numeric or date columns.

Note : If any values in the database contain one of the wildcard characters and you use that wildcard character in the search criteria, check the search results carefully. For example, if you have the following item values in the database:

- o 111\_12345
- o 111c12345
- o 111b12345

If you create a search criteria of Item:Item LIKE 111\_12345, then all the previous values are returned, in addition to the 111\_12345 value. For additional examples of using wildcards, see Search criteria examples.

