
import { useState } from "react";
import "./App.css";

function App() {
  // Store the evaluation results
  const [models, setModels] = useState([]);

  // Track whether an evaluation is running
  const [loading, setLoading] = useState(false);

  // Store API error messages
  const [error, setError] = useState("");

  async function compareModels() {
    // Reset the interface before starting an evaluation
    setLoading(true);
    setError("");
    setModels([]);

    try {
      // Request evaluation results from the backend
      const response = await fetch(
        "http://127.0.0.1:8000/compare"
      );

      // Check the HTTP response status
      if (!response.ok) {
        throw new Error("Failed to load model results.");
      }

      // Convert the JSON response into JavaScript data
      const data = await response.json();

      // Update the model results
      setModels(data.models);

    } catch (err) {
      // Display the error message
      setError(err.message);

    } finally {
      // Restore the button after success or failure
      setLoading(false);
    }
  }

  return (
    <div className="dashboard">
      <header className="header">
        <h1>ModelGuard AI</h1>
        <p>Machine Learning Evaluation & Testing Platform</p>
      </header>

      <main className="content">
        <h2>Model Comparison</h2>
        <p>Compare machine learning model performance.</p>

        {/* Disable the button during evaluation */}
        <button
          onClick={compareModels}
          disabled={loading}
        >
          {loading ? "Evaluating Models..." : "Compare Models"}
        </button>

        {/* Display API errors */}
        {error && (
          <p className="error" role="alert">{error}</p>
        )}

        {/* Render one card for each model */}
        <div className="model-grid">
          {models.map((model) => (
            <div className="model-card" key={model.model}>
              <h3>{model.model}</h3>

              <p>
                Accuracy: {(model.accuracy * 100).toFixed(2)}%
              </p>

              <p>
                Precision: {(model.precision * 100).toFixed(2)}%
              </p>

              <p>
                Recall: {(model.recall * 100).toFixed(2)}%
              </p>

              <p>
                F1-score: {(model.f1_score * 100).toFixed(2)}%
              </p>
            </div>
          ))}
        </div>
      </main>
    </div>
  );
}

export default App;
