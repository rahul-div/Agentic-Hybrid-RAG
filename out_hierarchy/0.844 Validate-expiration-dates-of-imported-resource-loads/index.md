## 0.844 Validate expiration dates of imported resource loads

When resource loads or dependent demands are imported in the ImpResLoadDetail and ImpDepDmdStatic tables respectively, they are validated for their expiration dates. The logic of copying imported resource load details and the imported dependent demands are similar to non-perishable.

The ImpResLoadDetail:ExpDate is validated against ImpResLoadDetail:WhenLoaded. If ImpResLoadDetail:ExpDate is earlier than ImpResLoadDetail:WhenLoaded, the system generates an exception but proceeds with loading.

The expiration date of ImpDepDmdStatic is validated against ImpDepDmdStatic:StartDate. If the expiration date is earlier than ImpDepDmdStatic:StartDate, the system generates an exception but proceeds with the planning.

