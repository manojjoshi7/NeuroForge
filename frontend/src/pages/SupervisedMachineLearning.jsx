
import { useState } from "react";
import "../styles/supervised-machine-learning.css";
import { API_BASE_URL } from "../config/api";

export default function SupervisedMachineLearning() {

    // ------------------------------------------------
    // States
    // ------------------------------------------------

    const [file, setFile] = useState(null);
    const [datasetId, setDatasetId] = useState(null);
    const [columns, setColumns] = useState([]);

    const [preview, setPreview] = useState([]);

    const [uploadStatus, setUploadStatus] = useState("");
    const [trainStatus, setTrainStatus] = useState("");

    const [showConfig, setShowConfig] = useState(false);
    const [showResults, setShowResults] = useState(false);

    const [target, setTarget] = useState("");
    const [task, setTask] = useState("auto");

    const [catEncoding, setCatEncoding] = useState("onehot");
    const [textVectorizer, setTextVectorizer] = useState("tfidf");

    const [textColumns, setTextColumns] = useState([]);
    const [ordinalColumns, setOrdinalColumns] = useState([]);

    const [ordinalOrders, setOrdinalOrders] = useState("");

    const [results, setResults] = useState([]);
    const [bestModel, setBestModel] = useState("");
    const [trainedTask, setTrainedTask] = useState("");
    const [trainedTarget, setTrainedTarget] = useState("");

    const [predictionInput, setPredictionInput] = useState("");
    const [predictionOutput, setPredictionOutput] = useState("");

    const [isTraining, setIsTraining] = useState(false);


    // ------------------------------------------------
    // Upload CSV
    // ------------------------------------------------

    const uploadCSV = async () => {

        if (!file) {
            setUploadStatus("Choose a CSV file first.");
            return;
        }

        const form = new FormData();
        form.append("file", file);

        setUploadStatus("Uploading...");

        try {

            const response = await fetch(`${API_BASE_URL}/api/upload-file-for-supervised-ml`, {
                method: "POST",
                body: form
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.detail || "Upload failed");
            }

            setDatasetId(data.dataset_id);
            setColumns(data.columns);
            setPreview(data.preview);

            setTarget(data.columns[0] || "");

            setUploadStatus(
                `${data.filename}: ${data.rows} rows, ${data.columns.length} columns`
            );

            setShowConfig(true);
            setShowResults(false);

        } catch (error) {
            setUploadStatus(error.message);
        }
    };


    // ------------------------------------------------
    // Handle Multiple Select
    // ------------------------------------------------

    const handleMultiSelect = (event, setter) => {

        const values = Array.from(
            event.target.selectedOptions,
            option => option.value
        );

        setter(values);
    };


    // ------------------------------------------------
    // Train Models
    // ------------------------------------------------

    const trainModels = async () => {

        if (!datasetId) return;

        let parsedOrders = {};

        try {

            parsedOrders = ordinalOrders.trim()
                ? JSON.parse(ordinalOrders)
                : {};

        } catch {
            setTrainStatus("Ordinal order must be valid JSON.");
            return;
        }

        const payload = {
            dataset_id: datasetId,
            target: target,
            task: task,
            text_columns: textColumns,
            ordinal_columns: ordinalColumns,
            ordinal_orders: parsedOrders,
            categorical_encoding: catEncoding,
            text_vectorizer: textVectorizer
        };

        setTrainStatus("Training models. This may take a few minutes...");
        setIsTraining(true);

        try {

            const response = await fetch(`${API_BASE_URL}/api/train-for-supervised-ml`, {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify(payload)
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.detail || "Training failed");
            }

            setTrainStatus(`Training complete. Task: ${data.task}`);

            setResults(data.results);
            setBestModel(data.best_model);
            setTrainedTask(data.task);
            setTrainedTarget(data.target);

            setDatasetId(data.dataset_id);

            setShowResults(true);

        } catch (error) {

            setTrainStatus(error.message);

        } finally {

            setIsTraining(false);

        }
    };


    // ------------------------------------------------
    // Prediction
    // ------------------------------------------------

    const predict = async () => {

        try {

            const features = JSON.parse(predictionInput);

            const response = await fetch(`${API_BASE_URL}/api/predict/${datasetId}`, {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({ features })
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.detail || "Prediction failed");
            }

            setPredictionOutput(
                JSON.stringify(data, null, 2)
            );

        } catch (error) {

            setPredictionOutput(error.message);

        }
    };


    // ------------------------------------------------
    // Render Component
    // ------------------------------------------------

    return (

        <main className="container">

            <header>
                <p className="eyebrow">
                    MACHINE LEARNING WORKBENCH
                </p>
                
                <h1>Supervised ML Studio</h1>
                
                <p>
                    Upload a CSV, choose the target and configure
                    preprocessing to train classification or regression models.
                </p>
            </header>


            {/* 1. Upload CSV */}

            <section className="panel">

                <h2>1. Upload CSV</h2>

                <div className="upload-row">

                    <input
                        type="file"
                        accept=".csv"
                        onChange={(e) => setFile(e.target.files[0])}
                    />

                    <button onClick={uploadCSV}>
                        Upload and preview
                    </button>

                </div>

                <p className="status">{uploadStatus}</p>


                {/* CSV Preview */}

                {preview.length > 0 && (

                    <div className="table-wrap">

                        <table>

                            <thead>
                                <tr>
                                    {columns.map((column, index) => (
                                        <th key={index}>{column}</th>
                                    ))}
                                </tr>
                            </thead>

                            <tbody>

                                {preview.map((row, index) => (

                                    <tr key={index}>

                                        {columns.map((column, i) => (
                                            <td key={i}>
                                                {String(row[column] ?? "")}
                                            </td>
                                        ))}

                                    </tr>

                                ))}

                            </tbody>

                        </table>

                    </div>

                )}

            </section>


            {/* 2. Configure Training */}

            {showConfig && (

                <section className="panel">

                    <h2>2. Configure training</h2>

                    <div className="grid">

                        <label>
                            Target column

                            <select
                                value={target}
                                onChange={(e) => setTarget(e.target.value)}
                            >

                                {columns.map((column, index) => (
                                    <option key={index} value={column}>
                                        {column}
                                    </option>
                                ))}

                            </select>
                        </label>


                        <label>
                            Problem type

                            <select
                                value={task}
                                onChange={(e) => setTask(e.target.value)}
                            >

                                <option value="auto">Automatic detection</option>
                                <option value="classification">Classification</option>
                                <option value="regression">Regression</option>

                            </select>
                        </label>


                        <label>
                            Categorical encoding

                            <select
                                value={catEncoding}
                                onChange={(e) => setCatEncoding(e.target.value)}
                            >

                                <option value="onehot">One-Hot Encoding</option>
                                <option value="ordinal">
                                    Ordinal Encoding (automatic category order)
                                </option>

                            </select>
                        </label>


                        <label>
                            Text vectorizer

                            <select
                                value={textVectorizer}
                                onChange={(e) => setTextVectorizer(e.target.value)}
                            >

                                <option value="tfidf">TfidfVectorizer</option>
                                <option value="count">CountVectorizer</option>

                            </select>
                        </label>

                    </div>


                    {/* Multiple Select */}

                    <div className="grid">

                        <label>
                            Text columns

                            <select
                                multiple
                                size="5"
                                value={textColumns}
                                onChange={(e) =>
                                    handleMultiSelect(e, setTextColumns)
                                }
                            >

                                {columns.map((column, index) => (
                                    <option key={index} value={column}>
                                        {column}
                                    </option>
                                ))}

                            </select>

                            <small>
                                Use Ctrl/Cmd to select multiple columns.
                                Text columns are excluded from categorical encoding.
                            </small>

                        </label>


                        <label>
                            Ordinal columns

                            <select
                                multiple
                                size="5"
                                value={ordinalColumns}
                                onChange={(e) =>
                                    handleMultiSelect(e, setOrdinalColumns)
                                }
                            >

                                {columns.map((column, index) => (
                                    <option key={index} value={column}>
                                        {column}
                                    </option>
                                ))}

                            </select>

                            <small>
                                Optional. For known order (e.g. Low, Medium, High),
                                enter the order below.
                            </small>

                        </label>

                    </div>


                    {/* Ordinal Order */}

                    <label>
                        Ordinal category order (JSON)

                        <textarea
                            rows="3"
                            value={ordinalOrders}
                            onChange={(e) => setOrdinalOrders(e.target.value)}
                            placeholder='{"rating":["Low","Medium","High"]}'
                        />

                    </label>


                    <p className="hint">
                        LabelEncoder is applied to classification target labels.
                        Numeric columns are imputed and scaled. Other categorical
                        columns use the selected categorical encoding.
                    </p>


                    <button
                        onClick={trainModels}
                        disabled={isTraining}
                    >
                        {isTraining
                            ? "Training..."
                            : "Train and compare models"}
                    </button>

                    <p className="status">{trainStatus}</p>

                </section>

            )}


            {/* 3. Model Comparison */}

            {showResults && (

                <section className="panel">

                    <h2>3. Model comparison</h2>

                    <div className="best">

                        Best model: {bestModel}
                        {" | "}
                        Task: {trainedTask}
                        {" | "}
                        Target: {trainedTarget}

                    </div>


                    {/* Results Table */}

                    <div className="table-wrap">

                        <table>

                            <thead>

                                <tr>

                                    {results.length > 0 &&
                                        Object.keys(results[0]).map((key, index) => (
                                            <th key={index}>{key}</th>
                                        ))
                                    }

                                </tr>

                            </thead>

                            <tbody>

                                {results.map((row, index) => (

                                    <tr key={index}>

                                        {Object.keys(row).map((key, i) => (
                                            <td key={i}>
                                                {String(row[key] ?? "N/A")}
                                            </td>
                                        ))}

                                    </tr>

                                ))}

                            </tbody>

                        </table>

                    </div>


                    {/* Prediction */}

                    <h3>Prediction</h3>

                    <p className="hint">
                        Enter one JSON object containing every feature column.
                        Example: {"{"}"age": 31, "city": "Delhi", "review": "good service"{"}"}
                    </p>


                    <textarea
                        rows="5"
                        value={predictionInput}
                        onChange={(e) => setPredictionInput(e.target.value)}
                        placeholder='{"feature_name": "value"}'
                    />


                    <button onClick={predict}>
                        Predict
                    </button>


                    <pre>{predictionOutput}</pre>

                </section>

            )}

        </main>

    );
}
