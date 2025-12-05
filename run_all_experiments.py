
import os
import json
import pandas as pd
import experiment_runner
import matplotlib.pyplot as plt

def run_all():
    datasets_dir = 'datasets'
    output_dir = 'results/comprehensive_experiments'
    os.makedirs(output_dir, exist_ok=True)
    
    k_shots = [1, 3, 5, 10]
    n_runs = 10
    
    all_results = {}
    summary_list = []
    
    # Get all CSV files
    files = [f for f in os.listdir(datasets_dir) if f.endswith('.csv')]
    
    print(f"Found {len(files)} datasets: {files}")
    
    for filename in files:
        dataset_name = os.path.splitext(filename)[0]
        csv_path = os.path.join(datasets_dir, filename)
        
        print(f"\nProcessing {dataset_name}...")
        
        try:
            # Load data
            X, y, label_col = experiment_runner.load_data(csv_path)
            print(f"  Loaded {X.shape} samples")
            
            # Run experiments
            results_df, summary_df = experiment_runner.run_experiments(
                X, y, k_shots=k_shots, n_runs=n_runs, output_dir=os.path.join(output_dir, dataset_name)
            )
            
            # Save plot
            plot_filename = f"{dataset_name}_metrics.png"
            experiment_runner.plot_metrics(summary_df, output_dir=output_dir, filename=plot_filename)
            
            # Store results
            all_results[dataset_name] = {
                'results': results_df.to_dict(orient='records'),
                'summary': summary_df.to_dict(orient='records')
            }
            
            # Add to summary list
            summary_df['dataset'] = dataset_name
            summary_list.append(summary_df)
            
        except Exception as e:
            print(f"  Error processing {dataset_name}: {e}")
            import traceback
            traceback.print_exc()
            
    # Save all results to JSON
    json_path = os.path.join(output_dir, 'all_results.json')
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved all results to {json_path}")
    
    # Save combined summary CSV
    if summary_list:
        combined_summary = pd.concat(summary_list, ignore_index=True)
        # Reorder columns to put dataset first
        cols = ['dataset'] + [c for c in combined_summary.columns if c != 'dataset']
        combined_summary = combined_summary[cols]
        
        csv_path = os.path.join(output_dir, 'all_results_summary.csv')
        combined_summary.to_csv(csv_path, index=False)
        print(f"Saved combined summary to {csv_path}")
        
    # Generate HTML Viewer
    generate_html_viewer(all_results, output_dir)

def generate_html_viewer(all_results, output_dir):
    html_content = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Few-Shot Experiment Results</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        body { font-family: sans-serif; margin: 20px; background-color: #f5f5f5; }
        .container { max-width: 1200px; margin: 0 auto; background-color: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        h1 { color: #333; border-bottom: 2px solid #eee; padding-bottom: 10px; }
        .dataset-section { margin-bottom: 40px; border-bottom: 1px solid #eee; padding-bottom: 20px; }
        .dataset-title { font-size: 1.5em; color: #0066cc; margin-bottom: 10px; }
        .metrics-table { width: 100%; border-collapse: collapse; margin-bottom: 20px; }
        .metrics-table th, .metrics-table td { border: 1px solid #ddd; padding: 8px; text-align: center; }
        .metrics-table th { background-color: #f2f2f2; }
        .chart-container { position: relative; height: 400px; width: 100%; }
        .img-container { text-align: center; margin-top: 20px; }
        .img-container img { max-width: 100%; border: 1px solid #ddd; border-radius: 4px; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Few-Shot Experiment Results</h1>
        
        <div class="dataset-section">
            <div class="dataset-title">Dataset Comparison (Accuracy)</div>
            <div id="comparison-table-accuracy"></div>
        </div>

        <div class="dataset-section">
            <div class="dataset-title">Dataset Comparison (AUC)</div>
            <div id="comparison-table-auc"></div>
        </div>

        <div class="dataset-section">
            <div class="dataset-title">Dataset Comparison (Precision)</div>
            <div id="comparison-table-precision"></div>
        </div>

        <div class="dataset-section">
            <div class="dataset-title">Dataset Comparison (Recall)</div>
            <div id="comparison-table-recall"></div>
        </div>

        <div class="dataset-section">
            <div class="dataset-title">Dataset Comparison (F1 Score)</div>
            <div id="comparison-table-f1_macro"></div>
        </div>

        <div id="content"></div>
    </div>

    <script>
        const data = DATA_PLACEHOLDER;

        const contentDiv = document.getElementById('content');

        // --- Helper: Generate Comparison Table ---
        function generateTable(metricKey, containerId) {
            const container = document.getElementById(containerId);
            const table = document.createElement('table');
            table.className = 'metrics-table';
            
            // Get all unique k-shots
            const allKShots = new Set();
            Object.values(data).forEach(d => d.summary.forEach(r => allKShots.add(r.k_shot)));
            const sortedKShots = Array.from(allKShots)
                .filter(k => k !== 0 && k !== 7)
                .sort((a, b) => a - b);
            
            // Header
            const thead = document.createElement('thead');
            const headerRow = document.createElement('tr');
            const thDataset = document.createElement('th');
            thDataset.textContent = 'Dataset';
            headerRow.appendChild(thDataset);
            
            sortedKShots.forEach(k => {
                const th = document.createElement('th');
                th.textContent = `k=${k}`;
                headerRow.appendChild(th);
            });
            thead.appendChild(headerRow);
            table.appendChild(thead);
            
            // Body
            const tbody = document.createElement('tbody');
            Object.entries(data).sort().forEach(([datasetName, datasetData]) => {
                const tr = document.createElement('tr');
                const tdName = document.createElement('td');
                tdName.textContent = datasetName;
                tdName.style.fontWeight = 'bold';
                tr.appendChild(tdName);
                
                sortedKShots.forEach(k => {
                    const row = datasetData.summary.find(r => r.k_shot === k);
                    const td = document.createElement('td');
                    if (row) {
                        const mean = row[`${metricKey}_mean`];
                        const std = row[`${metricKey}_std`];
                        td.textContent = `${parseFloat(mean).toFixed(3)} ± ${parseFloat(std).toFixed(3)}`;
                        
                        // Color Gradient
                        const val = parseFloat(mean);
                        if (!isNaN(val)) {
                            // Map 0-1 to Red-Yellow-Green (0-120 hue)
                            const hue = val * 120; 
                            td.style.backgroundColor = `hsla(${hue}, 70%, 85%, 1)`;
                        }
                    } else {
                        td.textContent = '-';
                    }
                    tr.appendChild(td);
                });
                tbody.appendChild(tr);
            });
            table.appendChild(tbody);
            container.appendChild(table);
        }

        // Generate Tables
        generateTable('accuracy', 'comparison-table-accuracy');
        generateTable('auc', 'comparison-table-auc');
        generateTable('precision', 'comparison-table-precision');
        generateTable('recall', 'comparison-table-recall');
        generateTable('f1_macro', 'comparison-table-f1_macro');

        // --- Generate Individual Dataset Sections ---
        for (const [datasetName, datasetData] of Object.entries(data)) {
            const section = document.createElement('div');
            section.className = 'dataset-section';
            
            // Title
            const title = document.createElement('div');
            title.className = 'dataset-title';
            title.textContent = datasetName;
            section.appendChild(title);
            
            // Table
            const table = document.createElement('table');
            table.className = 'metrics-table';
            
            // Header
            const thead = document.createElement('thead');
            const headerRow = document.createElement('tr');
            ['K-Shot', 'Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC'].forEach(text => {
                const th = document.createElement('th');
                th.textContent = text;
                headerRow.appendChild(th);
            });
            thead.appendChild(headerRow);
            table.appendChild(thead);
            
            // Body
            const tbody = document.createElement('tbody');
            datasetData.summary.filter(r => r.k_shot !== 0 && r.k_shot !== 7).forEach(row => {
                const tr = document.createElement('tr');
                
                // Helper to format mean +/- std
                const fmt = (mean, std) => `${parseFloat(mean).toFixed(3)} ± ${parseFloat(std).toFixed(3)}`;
                
                [
                    row.k_shot,
                    fmt(row.accuracy_mean, row.accuracy_std),
                    fmt(row.precision_mean, row.precision_std),
                    fmt(row.recall_mean, row.recall_std),
                    fmt(row.f1_macro_mean, row.f1_macro_std),
                    fmt(row.auc_mean, row.auc_std)
                ].forEach(val => {
                    const td = document.createElement('td');
                    td.textContent = val;
                    tr.appendChild(td);
                });
                tbody.appendChild(tr);
            });
            table.appendChild(tbody);
            section.appendChild(table);
            
            // Image
            const imgContainer = document.createElement('div');
            imgContainer.className = 'img-container';
            const img = document.createElement('img');
            img.src = `${datasetName}_metrics.png`;
            img.alt = `${datasetName} Metrics Chart`;
            imgContainer.appendChild(img);
            section.appendChild(imgContainer);
            
            contentDiv.appendChild(section);
        }
    </script>
</body>
</html>
    """
    
    # Embed data directly to avoid CORS issues with local file opening
    html_content = html_content.replace('DATA_PLACEHOLDER', json.dumps(all_results))
    
    with open(os.path.join(output_dir, 'results_viewer.html'), 'w') as f:
        f.write(html_content)
    print(f"Generated HTML viewer at {os.path.join(output_dir, 'results_viewer.html')}")

if __name__ == '__main__':
    run_all()
