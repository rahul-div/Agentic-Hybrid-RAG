## 2.330 Qualifier

This field value changes based on the objective selected. Select a qualifier to which an objective that is being defined must be applied. Based on the qualifier selected, corresponding fields to enter values for the qualifier are enabled.

If you select Custom , the Custom Syntax field is enabled. For an objective selected in the Objective field, in the Custom Syntax field, you can enter appropriate conditions that include logical operators such as and, or, and not; comma and semi-colon can be used as the separator between conditions. Typical custom syntax includes,

```
and(condition1,condition2) or(condition1;condition2) not(condition) An example of a custom syntax for the Minimize Fresh Starts objective: and(or(buffer.type(I),buffer.type(S)),not(buffer.group(Grp1)))
```

LPOpt can interpret only two conditions inside a logical filter. Custom syntax such as or (condition1,condition2,condition3) will not be interpreted correctly. The correct way to include multiple filter conditions is to use them in a nested manner. For example, to check for condition1 or condition2, or condition3, the syntax is or(condition1, or(condition2, condition3))

Date based filters can be part of the custom syntax. Typical date based filters include,

```
before(date) on_or_before(date) after(date) on_or_after(date)
```

An example of a custom syntax with date based filter, for the Maximize independent demand satisfaction for layer objective:

and(layer(Layer1),and(on\_or\_after(2016-01-04),before(2016-02-04)))

