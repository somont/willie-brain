use lancedb::connect;
use arrow_array::{RecordBatchIterator, StringArray, Float32Array, FixedSizeListArray};
use arrow_schema::{DataType, Field, Schema};
use arrow_array::cast::AsArray;
use std::sync::Arc;
use anyhow::{Result, Context};
use clap::{Parser, Subcommand};
use futures::StreamExt;
use lance_arrow::FixedSizeListArrayExt;
use lancedb::query::{QueryBase, ExecutableQuery};

#[derive(Parser)]
#[command(name = "willie-brain")]
#[command(about = "High-performance context memory for Willie 🤡", long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Save a message to the brain
    Remember {
        text: String,
        role: String,
        /// Vector as a JSON array string
        vector_json: String,
    },
    /// Find similar messages
    Search {
        /// Query vector as a JSON array string
        vector_json: String,
        #[arg(short, long, default_value_t = 5)]
        limit: usize,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let path = "/home/shane/.openclaw/workspace/willie-brain/data/brain";
    std::fs::create_dir_all(path)?;
    
    let db = connect(path).execute().await.context("Failed to connect to DB")?;
    let table_name = "context_history";
    let dimensions = 1536;

    let schema = Arc::new(Schema::new(vec![
        Field::new("text", DataType::Utf8, false),
        Field::new("role", DataType::Utf8, false),
        Field::new("vector", DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, true)),
            dimensions
        ), false),
    ]));

    // Open or create table
    let table = match db.open_table(table_name).execute().await {
        Ok(t) => t,
        Err(_) => {
            let batches = RecordBatchIterator::new(vec![], schema.clone());
            db.create_table(table_name, Box::new(batches)).execute().await?
        }
    };

    match cli.command {
        Commands::Remember { text, role, vector_json } => {
            let vec_data: Vec<f32> = serde_json::from_str(&vector_json)?;
            if vec_data.len() != dimensions as usize {
                 anyhow::bail!("Invalid vector dimensions. Expected {}, got {}", dimensions, vec_data.len());
            }

            let text_array = Arc::new(StringArray::from(vec![text]));
            let role_array = Arc::new(StringArray::from(vec![role]));
            
            let values = Float32Array::from(vec_data);
            let vector_array = Arc::new(FixedSizeListArray::try_new_from_values(values, dimensions)?);

            let batch = arrow_array::RecordBatch::try_new(
                schema.clone(),
                vec![text_array, role_array, vector_array]
            )?;

            table.add(Box::new(RecordBatchIterator::new(vec![Ok(batch)], schema.clone()))).execute().await?;
            println!("✅ Brain updated.");
        }
        Commands::Search { vector_json, limit } => {
            let vec_data: Vec<f32> = serde_json::from_str(&vector_json)?;
            let mut stream = table.query()
                .nearest_to(vec_data.as_slice())?
                .limit(limit)
                .execute()
                .await?;

            println!("🧠 Found context:");
            while let Some(batch_result) = stream.next().await {
                let batch = batch_result?;
                let texts = batch.column_by_name("text").unwrap().as_string::<i32>();
                let roles = batch.column_by_name("role").unwrap().as_string::<i32>();
                for i in 0..batch.num_rows() {
                    println!("[{}] {}", roles.value(i), texts.value(i));
                }
            }
        }
    }

    Ok(())
}
