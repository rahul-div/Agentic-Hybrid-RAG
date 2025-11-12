## 0.926 Calculate and adjust statistical safety stock: logical flow

When run, the Statistical Safety Stock process has the following logical flow. The system:

VIEXPIGE- 17

1. Reads the SKUs selected in the data search associated with this process.
2. Reads average demand from the AvgDmd table. This data may be time-phased or time-invariant. The data for this step was either calculated or imported by you from an external source.
3. Reads demand variance from the DmdVar table. This data may be time-phased or time-invariant. The data for this step was either calculated or imported by you from an external source.
4. Reads data input by you to the SKUSafetyStockParam columns StatSSCSL, CSLMetric, and DmdDistType. For time-phased CSL data the data is read from the CSLTemplate and CSLTemplateData tables.
5. Calculates statistical safety stock. The logic for how the safety stock is calculated depends on the type of probability distribution and the customer service criteria combination specified in Step 4.
6. If required (SKUSafetyStockParam:StatSSAdjOpt is either 2 or 3), adjusts the safety stock calculated in the previous step based on the adjustment. If CalcStatSSRule = 2 (Populate coverage duration), the system verifies that the statistical safety stock values obtained in the previous steps are factors (see Adjust safety stock quantities).
7. After the safety stock quantities have been calculated and adjusted, and depending on the settings you have specified in SKUSafetyStockParam:CalcStatSSRule, the system either populates the StatSS table or SKUSafetyStockParam:SSCov column, as follows:

If CalcStatSSRule = 1 (Populate quantities), the system writes the time-phased statistical safety stock values to the StatSS.

If yes, the system generates an exception and stops processing for this SKU. If no, the system calculates coverage duration (SKUSafetyStockParam:SSCov) as:

8. Retrieves the next SKU from the data search and repeats the previous steps.

