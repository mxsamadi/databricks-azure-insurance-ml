# Databricks notebook source
from pyspark.sql import functions as F

df = spark.range(10)

display(df)

print("Spark version:", spark.version)

# COMMAND ----------

from pyspark.sql import functions as F

n = 100_000

df = spark.range(n).withColumnRenamed("id", "policy_id")

df = (
    df
    .withColumn(
        "state",
        F.element_at(
            F.array(*[F.lit(s) for s in
                ["MD", "VA", "NY", "CA", "TX", "FL"]]),
            (F.floor(F.rand(42) * 6) + 1).cast("int")
        )
    )
    .withColumn(
        "industry",
        F.element_at(
            F.array(*[F.lit(i) for i in
                ["Retail", "Construction", "Manufacturing",
                 "Technology", "Healthcare"]]),
            (F.floor(F.rand(43) * 5) + 1).cast("int")
        )
    )
    .withColumn(
        "annual_revenue",
        F.round(100000 + F.rand(44) * 9900000, 2)
    )
    .withColumn(
        "employee_count",
        (F.rand(45) * 500 + 1).cast("int")
    )
    .withColumn(
        "years_in_business",
        (F.rand(46) * 40 + 1).cast("int")
    )
    .withColumn(
        "prior_claims",
        (F.rand(47) * 4).cast("int")
    )
    .withColumn(
        "premium",
        F.round(1000 + F.rand(48) * 24000, 2)
    )
)

display(df.limit(10))

print("Total records:", df.count())

# COMMAND ----------

# Generate underlying risk score
df = df.withColumn(
    "risk_score",
    -3.0
    + 0.45 * F.col("prior_claims")
    + 0.003 * F.col("employee_count")
    - 0.025 * F.col("years_in_business")
    + F.when(F.col("industry") == "Construction", 0.8)
       .when(F.col("industry") == "Manufacturing", 0.5)
       .when(F.col("industry") == "Retail", 0.2)
       .otherwise(0.0)
)

# Convert risk score into probability using sigmoid
df = df.withColumn(
    "claim_probability",
    1 / (1 + F.exp(-F.col("risk_score")))
)

# Generate binary target variable
df = df.withColumn(
    "has_claim",
    F.when(
        F.rand(49) < F.col("claim_probability"), 1
    ).otherwise(0)
)

# Remove intermediate columns to prevent target leakage
df = df.drop("risk_score", "claim_probability")

display(df.limit(10))

# COMMAND ----------

display(
    df.groupBy("has_claim").agg(
        F.count("*").alias("total_policies"),
        F.round(
            F.count("*") / 100000 * 100, 2
        ).alias("percentage")
    )
)

print("Overall claim rate:")

display(
    df.select(
        F.round(F.avg("has_claim") * 100, 2)
        .alias("claim_rate_pct")
    )
)

# COMMAND ----------

df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable("insurance_policies")

print("Delta table created successfully.")

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT * FROM insurance_policies
# MAGIC LIMIT 10

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT COUNT(*) AS total_policies
# MAGIC FROM insurance_policies

# COMMAND ----------

# MAGIC %sql
# MAGIC DESCRIBE DETAIL insurance_policies

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     industry,
# MAGIC     COUNT(*) AS total_policies,
# MAGIC     SUM(has_claim) AS policies_with_claims,
# MAGIC     ROUND(AVG(has_claim) * 100, 2) AS claim_rate_pct
# MAGIC FROM insurance_policies
# MAGIC GROUP BY industry
# MAGIC ORDER BY claim_rate_pct DESC

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     prior_claims,
# MAGIC     COUNT(*) AS total_policies,
# MAGIC     SUM(has_claim) AS policies_with_claims,
# MAGIC     ROUND(AVG(has_claim) * 100, 2) AS claim_rate_pct
# MAGIC FROM insurance_policies
# MAGIC GROUP BY prior_claims
# MAGIC ORDER BY prior_claims

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     CASE
# MAGIC         WHEN employee_count <= 100 THEN 'Small'
# MAGIC         WHEN employee_count <= 300 THEN 'Medium'
# MAGIC         ELSE 'Large'
# MAGIC     END AS business_size,
# MAGIC     COUNT(*) AS total_policies,
# MAGIC     ROUND(AVG(has_claim) * 100, 2) AS claim_rate_pct
# MAGIC FROM insurance_policies
# MAGIC GROUP BY 1
# MAGIC ORDER BY claim_rate_pct DESC

# COMMAND ----------

from pyspark.sql import functions as F

df = spark.table("insurance_policies")

display(df.limit(5))

# COMMAND ----------

model_df = (
    df
    .withColumn(
        "revenue_per_employee",
        F.col("annual_revenue") / F.col("employee_count")
    )
    .withColumn(
        "premium_per_employee",
        F.col("premium") / F.col("employee_count")
    )
    .withColumn(
        "business_size",
        F.when(F.col("employee_count") <= 100, "Small")
         .when(F.col("employee_count") <= 300, "Medium")
         .otherwise("Large")
    )
    .withColumn(
        "log_revenue",
        F.log1p("annual_revenue")
    )
    .drop("policy_id")
)

display(model_df.limit(10))

# COMMAND ----------

display(
    model_df.select([
        F.count(
            F.when(F.col(c).isNull(), 1)
        ).alias(c)
        for c in model_df.columns
    ])
)

# COMMAND ----------

model_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable("insurance_model_data")

print("Model-ready dataset saved successfully.")
print("Total records:", model_df.count())
print("Total columns:", len(model_df.columns))

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT *
# MAGIC FROM insurance_model_data
# MAGIC LIMIT 10

# COMMAND ----------

model_df = spark.table("insurance_model_data")

pdf = model_df.toPandas()

print("Dataset shape:", pdf.shape)

display(pdf.head())

# COMMAND ----------

display(model_df)

# COMMAND ----------

