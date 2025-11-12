## 0.97 Search criteria examples

Examples of acceptable search criteria include:

| Table       | Column       | Operator    | Values      | Explanation                                                                             |
|-------------|--------------|-------------|-------------|-----------------------------------------------------------------------------------------|
| Item        | Wgt          | <           | 50          | Selects all Items whose weight is less than 50                                          |
| Map         | LastMo ve    | <=          | 03//01/2004 | Selects all maps whose LastMove date is less than or equal to (on or before) 03/01/2004 |
| DFU         | DmdUni t     | =           | 015-0140    | Selects all DFUs whose DmdUnit is 015-0140                                              |
| DFU         | DmdUni t     | =           | *           | Selects all DFUs                                                                        |
| Plan Orde r | NeedDa te    | >           | 11/01/2004  | Selects all plan orders whose NeedDate is greater than (later than) 11/01/2004          |
| CalD ata    | Avail        | >=          | 700         | Selects all CalData rows whose Avail value is greater than or equal to 700              |
| SKU         | Loc          | <>          | 015-0140    | Selects all SKUs except those whose Loc is 015- 0140                                    |
| ITEM        | Product Line | IS NOT NULL |             | Selects all Items where ProductLine contains a value                                    |
| ITEM        | Product Line | IS NULL     |             | Selects all Items where ProductLine does not contain any value                          |

| Table   | Column   | Operator   | Values                                                                                                              | Explanation                                                                                                                |
|---------|----------|------------|---------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------|
| Item    | Item     | LIKE       | Use LIKE with the %and _ wildcard characters, as shown in the following illustrations. See Use wildcard characters. | Use LIKE with the %and _ wildcard characters, as shown in the following illustrations. See Use wildcard characters.        |
| Item    | Item     | LIKE       | ABC%                                                                                                                | Items whose identifiers include the string ABC, preceded and followed by any number of characters                          |
| Item    | Item     | LIKE       | %ABC%                                                                                                               | Items whose identifiers include the string ABC, preceded and followed by any number of characters                          |
| Item    | Item     | LIKE       | %                                                                                                                   | All items                                                                                                                  |
| Item    | Item     | LIKE       | ________ (8 underscores)                                                                                            | Items whose identifiers are eight characters long                                                                          |
| Item    | Item     | LIKE       | _H______                                                                                                            | Items whose identifiers are eight-characters long and whose second character is H                                          |
| Item    | Item     | LIKE       | Use LIKE with the %and _ wildcard characters, as shown in the following illustrations. See Use wildcard characters. | Use LIKE with the %and _ wildcard characters, as shown in the following illustrations. See Use wildcard characters.        |
| Item    | Item     | LIKE       | ABC%                                                                                                                | Returns all Items except those whose identifiers begin with ABC, followed by any number of characters                      |
| Item    | Item     | LIKE       | %ABC%                                                                                                               | Returns all Items except those whose identifiers include the string ABC, preceded and followed by any number of characters |
| Item    | Item     | LIKE       | %                                                                                                                   | Does not return any Items                                                                                                  |
| Item    | Item     | LIKE       | ________ (8 underscores)                                                                                            | Returns all Items except those whose identifiers are 8-characters long                                                     |
| Item    | Item     | LIKE       | _H______                                                                                                            | Returns all Items except those whose identifiers are eight characters long and whose second character is H                 |

Note : DmdUnit, DmdGroup, Loc, Item, and ID primary key text values are always saved as uppercase. For example, if you apply a search with a criteria of loc.loc=New York, no data is returned. However, if you change the search criteria to loc.loc=NEW YORK, the appropriate data is returned.

