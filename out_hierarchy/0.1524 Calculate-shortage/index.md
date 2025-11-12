## 0.1524 Calculate shortage

Dynamic Deployment uses two columns in the SKU table to calculate shortage quantities for a location:

- l Dynamic Deployment Safety Stock Factor (SKUDeploymentParam:ShortageSSFactor)
- l Dynamic Deployment Shortage Duration (SKUDeploymentParam:ShortageDur )

Dynamic Deployment multiplies ShortageSSFactor by Safety Stock (SKU projection column SS) to calculate the minimum level of safety stock that must be maintained at a location. Dynamic Deployment recognizes that a location has a shortage when:

- l SKUProjStatic:AltConstrPOH falls below minimum safety stock.
- l SKUProjStatic:AltConstrPOH remains below minimum safety stock for longer than the Shortage Duration (SKUDeploymentParam:ShortageDur).

- l Dynamic Deployment attempts to generate recommended shipments whose quantities restore on hand of the location to a level at or above minimum safety stock. Shortage is calculated as a daily instantaneous value at the latest time the location is open for receiving, based on the DynDepSrc:ArrivCal.

