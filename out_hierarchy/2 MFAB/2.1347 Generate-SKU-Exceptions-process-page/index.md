## 2.1347 Generate SKU Exceptions process page

Use the Generate SKU Exceptions process page to set options for and to run the Generate SKU Exceptions process. With this process, you can define exceptions that you want to create; results are written to the SKUException table. This process reads from the SKU Statistics Static table. (Refer to the SKUStatStatic table for definitions of columns used in this process).

Note : Option set names are case sensitive.

When you run this process, the system stores the generated exceptions in the SKUException table. This process also dynamically calculates SKU statistics (see the SKUStatStatic table for definitions of columns used in this process).

