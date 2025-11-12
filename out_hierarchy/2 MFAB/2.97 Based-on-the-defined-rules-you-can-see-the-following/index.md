## 2.97 Based on the defined rules, you can see the following:

| Item   | Loc    | Criticality Group without Sub- segmentation   | Criticality Group with Sub- segmentation   |
|--------|--------|-----------------------------------------------|--------------------------------------------|
| Item1  | Store1 | Low Quantity - Low Margin                     | Low Quantity - Low Margin                  |
| Item2  | Store2 | Low Quantity - Low Margin                     | Default                                    |
| Item3  | Store3 | High Margin - High Revenue                    | High Margin - High Revenue                 |
| Item4  | Store4 | High Quantity - High Revenue                  | Low Quantity - Low Margin                  |
| Item5  | Store2 | High Margin - High Revenue                    | High Margin - High Revenue                 |

For example, Item2 at Store2 is calculated cumulatively based on the values available for each item category (Item: UDC\_ItemCategory) . Based on the rules of Fast Movers and Slow Movers for the Item Cumulative Forecast Quantity, the items are sub-segmented to the Default criticality group.

13. In Select Parameters, in Available Parameters , select the check box corresponding to the Target Service Level (Percentage) parameter and click Save .
14. In Review Groups, enter the following service levels for the criticality groups:
3. l High Margin - High Revenue : 99
4. l High Margin - High Quantity : 98

- l High Quantity - High Revenue : 95
- l Low Quantity - Low Margin :
- l
15. Run the Segment Portfolio process for Seg\_FcstVolMarginRev by selecting the Set Parameters check box.

```
90 Default : 80
```

