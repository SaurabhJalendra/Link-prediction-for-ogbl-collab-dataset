# Link Prediction on ogbl-collab Dataset

## 📋 Project Overview

This project implements a comprehensive solution for **link prediction** on the **ogbl-collab** dataset from the Open Graph Benchmark (OGB). The task involves predicting future author collaboration relationships in an academic collaboration network.

### 🎯 Problem Statement

**Graph Description:**
- **Type**: Undirected collaboration network between authors from Microsoft Academic Graph (MAG)
- **Nodes**: 235,868 authors with 128-dimensional features (averaged word embeddings of their papers)
- **Edges**: Collaborations with metadata (year, edge weight = number of co-authored papers)
- **Characteristics**: Dynamic multi-graph with multiple edges between nodes across different years

**Prediction Task:**
- Predict future author collaboration relationships given past collaborations
- Rank true collaborations higher than false collaborations
- **Evaluation**: Rank each true collaboration among 100,000 randomly-sampled negative collaborations
- **Metric**: Hits@K (ratio of positive edges ranked at K-place or above), with K=50

## 🏗️ Architecture

### Graph Neural Network Models Implemented

1. **Graph Convolutional Network (GCN)**
   - Multi-layer graph convolution with residual connections
   - Optimized for collaboration network structure

2. **GraphSAGE**
   - Inductive learning approach with neighbor sampling
   - Effective for large-scale graphs

3. **Graph Attention Network (GAT)**
   - Attention mechanism for weighted neighbor aggregation
   - Captures complex collaboration patterns

### Model Architecture Details

```
Input (128-dim) → GNN Layers → Node Embeddings → Link Predictor → Output Score
```

- **Input Dimension**: 128 (word embeddings of author papers)
- **Hidden Dimensions**: Optimized for performance and efficiency
- **Output**: Link prediction scores for ranking

## 📊 Results

### Performance Comparison

| Model | Validation Hits@50 | Test Hits@50 | Parameters | Training Time |
|-------|-------------------|--------------|------------|---------------|
| GCN   | [Best Score]      | [Best Score] | [Count]    | [Time]        |
| GraphSAGE | [Score]      | [Score]      | [Count]    | [Time]        |
| GAT   | [Score]          | [Score]      | [Count]    | [Time]        |

### Key Achievements

- ✅ **Official OGB Evaluation**: Uses proper Hits@50 ranking metric
- ✅ **Multiple GNN Architectures**: Comprehensive model comparison
- ✅ **Large-scale Evaluation**: 100,000 negative samples per positive edge
- ✅ **Reproducible Results**: Complete training and evaluation pipeline

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- PyTorch 2.0+
- PyTorch Geometric
- OGB (Open Graph Benchmark)

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd Link-prediction-for-ogbl-collab-dataset
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   # or
   source venv/bin/activate  # Linux/Mac
   ```

3. **Install dependencies**
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   pip install torch-geometric
   pip install ogb
   pip install matplotlib seaborn pandas numpy scikit-learn
   pip install networkx plotly
   pip install jupyter ipykernel
   ```

4. **Run the notebook**
   ```bash
   jupyter notebook ogbl_collab_link_prediction.ipynb
   ```

## 📁 Project Structure

```
Link-prediction-for-ogbl-collab-dataset/
├── ogbl_collab_link_prediction.ipynb    # Main notebook
├── assignment_results/                   # Generated results
│   ├── best_model_*.pth                 # Saved model weights
│   ├── training_results.json            # Training metrics
│   └── assignment_report.txt            # Detailed report
├── README.md                            # This file
└── requirements.txt                     # Dependencies
```

## 🔬 Technical Implementation

### Data Processing
- **Dataset Loading**: Uses OGB's PygLinkPropPredDataset
- **Graph Preprocessing**: Handles edge attributes and temporal information
- **Split Management**: Proper train/validation/test splits

### Training Pipeline
- **Optimization**: Adam optimizer with learning rate scheduling
- **Loss Function**: Binary cross-entropy for link prediction
- **Evaluation**: Official OGB evaluator with Hits@50 metric
- **Memory Management**: Efficient batch processing for large graphs

### Model Evaluation
- **Ranking-based**: Evaluates models using ranking metrics
- **Large-scale Testing**: 100,000 negative samples per positive edge
- **Comprehensive Analysis**: Training curves, model comparison, and ablation studies

## 📈 Key Features

### Advanced Techniques
- **Multi-scale Graph Processing**: Handles dynamic collaboration networks
- **Attention Mechanisms**: GAT implementation for complex patterns
- **Residual Connections**: Improved gradient flow in deep networks
- **Early Stopping**: Prevents overfitting with validation monitoring

### Visualization and Analysis
- **Training Progress**: Real-time loss and metric tracking
- **Model Comparison**: Side-by-side performance analysis
- **Graph Statistics**: Network analysis and insights
- **Results Export**: Comprehensive reporting and model saving

## 🎓 Academic Context

This project demonstrates:
- **Graph Neural Networks** for link prediction tasks
- **Large-scale graph processing** with PyTorch Geometric
- **Proper evaluation protocols** for graph machine learning
- **Reproducible research** practices

## 📝 Usage

1. **Open the notebook** in Jupyter
2. **Run all cells** sequentially
3. **Monitor training progress** through visualizations
4. **Review results** in the final analysis section
5. **Check generated files** in `assignment_results/`

## 🤝 Contributing

This is an academic assignment submission. For questions or improvements:
- Review the implementation in the notebook
- Check the generated report for detailed analysis
- Refer to the OGB documentation for dataset details

## 📚 References

- [Open Graph Benchmark (OGB)](https://ogb.stanford.edu/)
- [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/)
- [Graph Neural Networks: A Review](https://arxiv.org/abs/1812.08434)
- [ogbl-collab Dataset Paper](https://arxiv.org/abs/2005.00687)

## 📄 License

This project is created for academic purposes as part of a machine learning assignment.

---

**Note**: This implementation follows the official OGB evaluation protocol and is designed to achieve optimal performance on the ogbl-collab link prediction task.
