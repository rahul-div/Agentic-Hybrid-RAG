## 0.1590 Attribute Based Planning

In the Attribute Based Planning (ABP), the WIP lots are matched with the Demand attributes and the attribute values specified in the demand attribute tables for customer order and forecast order to meet the demand. The WIP and Inventory lots specified in the Attribute tables corresponding to Inventory or VehicleLoadLine or SchedRcpts or PurchOrder or PlanOrder or PlanArriv or PlanPurch tables are tagged with the specific attribute value for the attribute that they impart to the product. Priority selection attributes should be defined in SourcingAttrib, ProductionMethodAttrib and PurchMethodAttrib tables and priorities will be overridden based on the demand attributes during alternate supply method selection during the demand planning.

The ABP output data is populated in different tables based on the WIP lots that are used for a certain supply plan or a demand plan. For demand plans, the attributes are populated in the Attribute tables corresponding to CustOrderStatus and FcstOrderStatus tables and for supply plans, it is populated in PlanOrder, PlanArriv and PlanPurch corresponding tables.

The ABP is available in SPARQ, for both base planning and incremental planning. However, ABP with SPARQ incremental planning is not supported if the base plan is generated from a different solver.

The following are the limitations of the ABP:

- l Priority between the attributes is not supported. All the attributes are checked with equal priority during lot matching.

- l Reporting of the attribute based inventory profiles is not supported. Pivot reporting is at the SKU level.
- l Attributes cannot be defined on the Safety Stock or Stock Orders. The safety stock can be defined only at the SKU level not at the SKU + Attribute level.
- l For REGULAR type of attributes, the safety stock orders can consume from the attribute based lots but the stock order release will not carry these attributes and hence can supply to any demand which have some specific attributes.
- l Inventory reallocation will be executed within the stock lots with empty attributes.
- l The excess cleanup will be executed for the stock lots with empty attributes.
- l String, Number and Date attribute types should have a heading or else these will be part of Forecast Attributes.

Demand Attributes : You can define the demand attributes in CustOrderAttr and FcstOrderAttrib tables directly or at a SKU level using SKUDemandParamAttrib table. The SKUDemandGroupAttrib is also used to define the Forecast Attributes that are considered in the sequence from FcstOrderAttrib, SKUDmdGroupParamAttrib and SKUDemandParamAttrib tables where ever attribute is defined.

JSON structure for Lot Matching demand attributes:

Below JSON structure can be used to define the Lot Matching attributes which will be matched against the Supply Attributes.

```
[{"attrName":"<ATTRNAME>" , "attrValue":"<ATTRVALUE>" , "attrOperator":"<OPERATOR>"} , {"attrName":"<ATTRNAME>" , "attrValue":"<ATTRVALUE>" , "attrOperator":"<OPERATOR>"}]
```

- l For Between operator supported by Date and Number attribute types, the Attribute value should be defined as [&lt;FROMVALUE&gt;, &lt;TOVALUE&gt;] . Delimiter should be specified in ATTRIBUTE\_ RANGEVALUE\_SEPARATOR of SRE\_NODE\_CONFIG\_PROPS property.
- l For string type attributes, a list of values can be defined with IN operator as &lt;VALUE1&gt;, &lt;VALUE2&gt;, &lt;VALUE3&gt; . Delimiter should be specified in ATTRIBUTE\_LIST\_SEPARATOR of SRE\_ NODE\_CONFIG\_PROPS property.
- l For Date Attribute type, the Date value should be defined in mm/dd/yyyy format by default. This should be configured in ATTRIBUTE\_DATE\_FORMAT property of SRE\_NODE\_CONFIG\_PROPS property.

Note : The MATCHCODE keyword should be used to specify any attribute defined in CustOrder.Project or FcstOrder.Project columns and should not be used to specify any attribute in the JSON.

Demand attributes examples for Lot Matching:

```
l [{"attrName":"MatchCode","attrValue":"MC1","attrOperator":"EQUA L"}, {"attrName":"Quality","attrValue":"80","attrOperator":"GREATER_ EQUAL"}] l [{"attrName":"MatchCode","attrValue":"MC1,MC2","attrOperator":"I N'},{"attrName":"Mfg_Loc_ID","attrValue":" [30,40]","attrOperator":"BETWEEN"},{"attrName":"Mfg_ Date","attrValue":" [02/01/2018,05/31/2018]","attrOperator":"BETWEEN"}] l [{"attrName":" MatchCode","attrValue":"ANY"},{"attrName":" Mfg_ Date ","attrValue":"01/17/2018","attrOperator":"GREATER"}] JSON structure for Supply Method Priority Override on Demand Attribute: [{"attrName":"<ATTRNAME>","attrValue":"<ATTRVALUE>","attrOperator":"EQ UAL","attrOverrideParam":"Priority", "attrOverrideValue":"<Value>"}, {"attrName":"<ATTRNAME>","attrValue":"<ATTRVALUE>","attrOperator":"EQU AL","attrOverrideParam":"Priority", "attrOverrideValue":"<Value>"}] attrOverrideValue defines the priority of the attribute. For example, if attrOverrideValue is 2 for Attribute1 and attrOverrideValue is 1 for Attribute2 then Attribute2 is given first priority. In this case the Operator should always be EQUAL. Examples of Supply Method Priority Override on Demand Attribute: The following is the sample JSON with Attributes SRC and PM_FG and two attribute values each. Priorities will be overridden based on the Supply Method Attribute on the respective Supply Method.
```

```
[{"attrName":"SRC","attrValue":"SRC1","attrOperator":"EQUAL","attrOver rideParam":"Priority","attrOverrideValue":"0"}, {"attrName":"SRC","attrValue":"SRC2","attrOperator":"EQUAL","attrOverr ideParam":"Priority","attrOverrideValue":"1"},{"attrName":"PM_ FG","attrValue":"PM1","attrOperator":"EQUAL","attrOverrideParam":"Prio rity","attrOverrideValue":"2"},{"attrName":"PM_ FG","attrValue":"PM2","attrOperator":"EQUAL","attrOverrideParam":"Prio rity","attrOverrideValue":"1"}]
```

Supply Attributes : You can define the supply attributes for supply lots in InventoryAttrib, PlanArrivAttrib, VehicleLoadLineAttrib, PlanOrderAttrib, SchedRcptsAttrib, PlanPurchAttrib, PurchOrderAttrib tables. You can also define multiple attribute lots for a single supply lot using the quantity field in the JSON.

Supply Attribute JSON structure:

Below JSON structure is used to define the supply attributes:

```
[{ "attribute" : [{"attrName":"<ATTRNAME>","attrValue":"<ATTRVALUE>"}, {"attrName":"<ATTRNAME>","attrValue":"<ATTRVALUE>"}], "quantity" : <LOTQTY>}, [{"attrName":"<ATTRNAME>","attrValue":"<ATTRVALUE>"}, {"attrName":"<ATTRNAME>","attrValue":"<ATTRVALUE>"}], "quantity" : <LOTQTY>}]
```

In Supply Attribute JSON, the quantity field is optional if the Supply lot consists of only one Attribute set. If quantity is not defined then the entire supply quantity is assigned to the single attribute set.

Supply attributes examples:

Inventory of 100 quantity can have the following JSON structures:

When the inventory record with 100 quantity has the same attribute set as the other inventory records, it can be defined in the following two ways:

```
l [{"attrName":"MatchCode","attrValue":"MC1"}, {"attrName":"Quality","attrValue":"80"}] l [{"attribute" : [{"attrName":"MatchCode","attrValue":"MC1"}, {"attrName":"Quality","attrValue":"80"}], "quantity" : 100}]
```

When the inventory record with 100 quantity has different attribute sets of 65 and 35 units, it can be defined in the following way:

```
[{ "attribute" : [{"attrName":"MatchCode","attrValue":"MC1"}, {"attrName":"Quality","attrValue":"80"}], "quantity" : 65}, {"attribute" : [{"attrName":"MatchCode","attrValue":"MC2"}, {"attrName":"Quality","attrValue":"100"}], "quantity" : 35}]
```

Inventory attribute record contains the attribute values and the associated quantity of the inventory lot.

Supply Method Priority Override attributes : Priority override to decide fresh planning on the supply methods for specific demands can be defined in ProductionMethodAttrib, SourcingAttrib and PurchMethodAttrib tables.

Supply Method Attribute JSON structure:

Below JSON can be used to define the supply method attribute. You can define only one attribute value.

```
[{"attrName":"<ATTRNAME>","attrValue":"<ATTRVALUE>"}]
```

Examples of Supply Method Attribute:

The following is sample JSON with Attributes SRC and PM\_FG and two attribute values for each. Priorities will be overridden based on the Supply Method Attribute on the respective Supply Method. Each Supply Method can import only one Attribute and one Attribute Value. Based on the match to the Demand Attribute the Priority will be overridden based on the Override Value on the Demand Attribute.

```
For sourcing, [{"attrName":"SRC","attrValue":"SRC1"}] For Production Method, [{"attrName":"PM_FG","attrValue":"PM1"}]
```

| Attribute Type   | Supported Operators    | Example                                                                                                                                                                                 |
|------------------|------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| String           | Equal                  | Match Code, Regulatory Attribute, Package Details                                                                                                                                       |
|                  | Not_Equal              | Regulatory attribute such as RoHs, Match Code                                                                                                                                           |
|                  | In                     | Manufacturing Location, Batch Attributes such as Quality, Build Numbers, Process Results, Qualified Mfg Plant, Match Code. 'In' operator will be used on ',' (comma) separated strings. |
|                  | Not_In                 | Manufacturing Location, Match Code. 'Not_In' operator will be used on ',' (comma) separated strings.                                                                                    |
| Numeric          | Equal                  | Quality, Mfg_Lot_Loc_Id etc. which can be represented by numeric.                                                                                                                       |
|                  | Not Equal              |                                                                                                                                                                                         |
|                  | Less , Less_Equal      |                                                                                                                                                                                         |
|                  | Greater, Greater_Equal |                                                                                                                                                                                         |
|                  | Between                | Steel Industry: Carbon %between values, Hardness > some Value. This is range operator. Range values are comma separated and enclosed by square brackets like '[]'                       |
| Date             | Equal                  |                                                                                                                                                                                         |
|                  | Not_Equal              |                                                                                                                                                                                         |
|                  | Less , Less_Equal      |                                                                                                                                                                                         |
|                  | Greater, Greater_Equal |                                                                                                                                                                                         |
|                  | Between                | Component Manufacturing Date > Specific Date or Year. This is range operator. Date range values are comma separated and enclosed by square brackets like '[]'                           |

