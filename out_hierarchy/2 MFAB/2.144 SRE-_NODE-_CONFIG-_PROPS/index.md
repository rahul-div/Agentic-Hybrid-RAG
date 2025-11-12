## 2.144 SRE\_NODE\_CONFIG\_PROPS

In the SRE\_NODE\_CONFIG\_PROPS table of the WWF (Foundation) schema, configure the following Service Runtime Environment (SRE) properties.

NumberOfSKUsPerBatch

Enter 10000.

SmallestNumber

Enter 0.00001.

SignificantDigits

Enter 12.

OracleSqlDirPath

Specifies the location of the Oracle SQL loader file.

Note : Before you configure this property, ensure that sqlldr.exe (Windows) or sqlldr (UNIX) exists in the directory.

- l Windows: If the Oracle client is installed at D:/oracle/product/11204\_client , specify the path as D:/oracle/product/11204\_client/bin .

- l UNIX: If the Oracle client is installed at \tools\oracle\product\11204\_client , specify the path as \tools\oracle\product\11204\_client\bin .

