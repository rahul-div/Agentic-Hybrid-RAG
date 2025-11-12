## 0.546 Define a date effective BOM component

In certain scenarios, the components of a BOM are effective only for a specific duration. Such business scenarios are relevant where changes in technology are rapid, components become obsolete at a faster rate, raw materials are seasonal (for example, CPG industries), and so on. During any time period, only components valid at that time must be used for planning.

To define the time validity of a primary component, use the following fields of the BOM table:

- l BOM:Eff
- l BOM:Disc

Note : To plan supply (generate plan order) for a finished product, at least one BOM must be defined for the product. Otherwise, the independent demand for the product is not met. If meet late or meet early durations are defined, the demand is moved early or late to find an effective BOM.

To define the time validity of an alternate component, use the following fields of the AltBOM table:

- l

- AltBOM:AltSubordEff

- l AltBOM:AltSubordDisc

To edit the BOM and AltBOM tables, use Flexible Editor. For more information, see Work with Flexible Editor pages.

