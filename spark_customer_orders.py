# Mini Spark Project: Customer & Order Data Analytics with PySpark
# Author: Ankit Sharma
# Date: September 2025

# ===============================
# 1. Setup & Dependencies
# ===============================
from pyspark.sql import SparkSession
from pyspark.sql.types import StructField, StructType, StringType, IntegerType, BooleanType, DateType
from pyspark.sql.functions import *
from pyspark.sql import Window

# Initialize Spark session
spark = SparkSession.builder \
        .appName("Mini Project - Customer Orders") \
        .master("yarn") \
        .getOrCreate()

# ===============================
# 2. Load Customers Data
# ===============================
hdfs_path = '/tmp/150MB/customers.csv'

schema = StructType([
    StructField('customer_id', IntegerType(), True),
    StructField('name', StringType(), True),
    StructField('city', StringType(), True),
    StructField('state', StringType(), True),
    StructField('country', StringType(), True),
    StructField('registration_date', DateType(), True),
    StructField('is_active', BooleanType(), True),
])

customers_df = spark.read \
    .format('csv') \
    .option('header', 'true') \
    .schema(schema) \
    .load(hdfs_path)

# Clean data & enrich with year/month
customers_df = customers_df.fillna({'city': 'Unknown', 'state': 'Unknown', 'country': 'Unknown'})
customers_df = customers_df \
    .withColumn('registration_date', to_date(col('registration_date'), 'yyyy-MM-dd')) \
    .withColumn('is_active', col('is_active').cast('boolean')) \
    .withColumn('registration_year', year('registration_date')) \
    .withColumn('registration_month', month('registration_date'))

# ===============================
# 3. Exploratory Analysis
# ===============================
print("Unique Cities:", customers_df.select(countDistinct('city')).collect()[0][0])
customers_df.groupBy('city').count().orderBy(col('count').desc()).show(5)
customers_df.groupBy('state','country').count().orderBy(col('count').desc()).show(5)
customers_df.groupBy('state').pivot('is_active').count().show()

# Oldest & newest customers per city
customers_df.groupBy('city').agg(
    min('registration_date').alias('oldest'),
    max('registration_date').alias('newest')
).show(5)

# ===============================
# 4. Window Functions
# ===============================
window_spec = Window.partitionBy('state').orderBy(col('registration_date'))
ranked_customers = customers_df.withColumn('rank', row_number().over(window_spec))
ranked_customers.select('customer_id','state','registration_date','rank').show(5)

# ===============================
# 5. Load Orders Data & Join
# ===============================
hdfs_path2 = '/tmp/10MB/orders.csv'

orders_df = spark.read \
    .format('csv') \
    .option('header', 'true') \
    .option('inferSchema', 'true') \
    .load(hdfs_path2)

customer_orders_df = customers_df.join(orders_df, 'customer_id', 'inner')

# ===============================
# 6. Business Insights
# ===============================
# Total orders per customer
customer_orders_df.groupBy('customer_id').count().orderBy(col('count').desc()).show(5)

# Total spent per customer
spending_df = customer_orders_df.groupBy('customer_id').agg(sum('total_amount').alias('total_spent'))
spending_df.orderBy(col('total_spent').desc()).show(5)

# Top spenders with dense_rank
window_sec = Window.orderBy(col("total_spent").desc())
ranked_spending = spending_df.withColumn("dense_rank", dense_rank().over(window_sec))
ranked_spending.show(5)

# Order status distribution
customer_orders_df.groupBy('status').count().show()

# Monthly order trends
customer_orders_df.withColumn('order_month', month(col('order_date'))) \
    .groupBy('order_month').count() \
    .orderBy('order_month').show()

# Monthly revenue trends
customer_orders_df.withColumn('order_month', month(col('order_date'))) \
    .groupBy('order_month').agg(sum('total_amount').alias('monthly_revenue')) \
    .orderBy('order_month').show()

# ===============================
# 7. Save Output
# ===============================
customers_df.write.mode('overwrite').parquet("Output_path/customers")
customer_orders_df.write.mode('overwrite').parquet("Output_path/customer_orders")

# Save as Hive tables
customers_df.write.mode("overwrite").saveAsTable("default.customers_cleaned")
customer_orders_df.write.mode("overwrite").saveAsTable("default.customer_orders")

print("Project execution completed successfully 🚀")
