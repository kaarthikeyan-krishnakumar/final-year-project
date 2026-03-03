import streamlit as st
import pandas as pd
import torch
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import networkx as nx
from models.hybrid_model import HybridModel

st.set_page_config(page_title="GCN-GRU Social Profile Inspector", layout="wide", page_icon="🕵️")

st.title("🕵️ GCN-GRU Social Profile Inspector")
st.markdown("This dashboard allows you to inspect network profiles and determine whether they are **Authentic**, **Potentially Inauthentic**, or **Inauthentic** based on our Hybrid Graph Neural Network & GRU model.")

@st.cache_resource
def load_model_and_data():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load dataset
    try:
        df = pd.read_csv("dataset.csv")
    except FileNotFoundError:
        st.error("dataset.csv not found! Please run train.py first.")
        return None, None, None, None
        
    # Load processed graph data
    try:
        data, temporal_x = torch.load("processed_data.pt", weights_only=False)
        data = data.to(device)
        temporal_x = temporal_x.to(device)
    except FileNotFoundError:
        st.error("processed_data.pt not found! Please run train.py first.")
        return None, None, None, None
        
    # Load model
    gcn_in_channels = data.x.size(1)
    model = HybridModel(gcn_in_channels=gcn_in_channels, gru_input_size=1, num_classes=3).to(device)
    try:
        model.load_state_dict(torch.load("hybrid_model.pth", weights_only=True))
        model.eval()
    except Exception as e:
        st.error(f"Failed to load model weights: {e}")
        return None, None, None, None

    # Compute all predictions once for efficiency
    with torch.no_grad():
        logits = model(data.x, data.edge_index, temporal_x)
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1).cpu().numpy()
        probs = probs.cpu().numpy()
        
    return df, preds, probs, data

df, preds, probs, data = load_model_and_data()

if df is not None:
    class_names = ['Authentic', 'Potentially Inauthentic', 'Inauthentic']
    
    # Add predicted class to df for easier filtering
    df['Predicted_Class'] = [class_names[p] for p in preds]
    df['Authentic_Prob'] = probs[:, 0]
    df['Potentially_Inauthentic_Prob'] = probs[:, 1]
    df['Inauthentic_Prob'] = probs[:, 2]
    
    # --- SIDEBAR ---
    st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2102/2102633.png", width=100)
    st.sidebar.header("Filter & Search")
    
    filter_option = st.sidebar.selectbox(
        "Show Profiles:",
        ("All Profiles", "Potentially Inauthentic Only", "Inauthentic Only", "Flagged (Both)")
    )
    
    # Filter dataset based on selection
    if filter_option == "Potentially Inauthentic Only":
        filtered_df = df[df['Predicted_Class'] == 'Potentially Inauthentic']
    elif filter_option == "Inauthentic Only":
        filtered_df = df[df['Predicted_Class'] == 'Inauthentic']
    elif filter_option == "Flagged (Both)":
        filtered_df = df[df['Predicted_Class'].isin(['Potentially Inauthentic', 'Inauthentic'])]
    else:
        filtered_df = df
        
    st.sidebar.write(f"**Found {len(filtered_df)} profiles.**")
    
    # User selection
    if len(filtered_df) > 0:
        # Provide a dropdown of user IDs from the filtered list
        user_list = filtered_df.index.tolist()
        user_id = st.sidebar.selectbox("Select User ID to Inspect:", user_list)
    else:
        st.sidebar.warning("No profiles match this filter.")
        st.stop()
        
    # Stats overview for the sidebar
    st.sidebar.markdown("---")
    st.sidebar.subheader("Global Network Stats")
    auth_pct = (preds == 0).sum() / len(preds) * 100
    pot_pct = (preds == 1).sum() / len(preds) * 100
    inauth_pct = (preds == 2).sum() / len(preds) * 100
    st.sidebar.write(f"🟢 Authentic: {auth_pct:.2f}%")
    st.sidebar.write(f"🟠 Potentially: {pot_pct:.2f}%")
    st.sidebar.write(f"🔴 Inauthentic: {inauth_pct:.2f}%")
    
    
    # --- MAIN DASHBOARD ---
    st.header(f"Inspecting User Profile: #{user_id}")
    predicted_class_id = preds[user_id]
    predicted_class_name = class_names[predicted_class_id]
    
    # Top metrics
    col1, col2, col3, col4 = st.columns(4)
    if predicted_class_id == 0:
        col1.success(f"Status: {predicted_class_name}")
    elif predicted_class_id == 1:
        col1.warning(f"Status: {predicted_class_name}")
    else:
        col1.error(f"Status: {predicted_class_name}")
        
    col2.metric("Authentic Conf.", f"{probs[user_id][0]:.1%}")
    col3.metric("Potential Conf.", f"{probs[user_id][1]:.1%}")
    col4.metric("Inauthentic Conf.", f"{probs[user_id][2]:.1%}")
    
    st.markdown("---")
    
    # --- CHARTS AND METRICS VS AVERAGE ---
    st.subheader("Profile Behavioral Analysis")
    user_data = df.iloc[user_id]
    
    # Calculate network averages
    avgs = df[['app_usage_time_min', 'message_sent_count', 'swipe_right_ratio', 'likes_received', 'mutual_matches', 'emoji_usage_rate']].mean()
    
    c1, c2 = st.columns([1, 2])
    
    with c1:
        st.markdown("### Raw Metrics")
        st.write(f"**App Usage (min):** {user_data.get('app_usage_time_min', 0):.0f} vs avg {avgs['app_usage_time_min']:.0f}")
        st.write(f"**Messages Sent:** {user_data.get('message_sent_count', 0):.0f} vs avg {avgs['message_sent_count']:.0f}")
        st.write(f"**Swipe Right Ratio:** {user_data.get('swipe_right_ratio', 0):.2f} vs avg {avgs['swipe_right_ratio']:.2f}")
        st.write(f"**Likes Received:** {user_data.get('likes_received', 0):.0f} vs avg {avgs['likes_received']:.0f}")
        st.write(f"**Mutual Matches:** {user_data.get('mutual_matches', 0):.0f} vs avg {avgs['mutual_matches']:.0f}")
        st.write(f"**Emoji Usage Rate:** {user_data.get('emoji_usage_rate', 0):.2f} vs avg {avgs['emoji_usage_rate']:.2f}")

    with c2:
        # Radar Chart
        categories = ['Usage Time', 'Messages', 'Swipe Ratio', 'Likes', 'Matches', 'Emojis']
        
        # Normalize for radar chart (0 to 1 scale based on max)
        def norm(val, col):
            return min(val / df[col].max(), 1.0) if df[col].max() > 0 else 0
            
        user_radar_vals = [
            norm(user_data['app_usage_time_min'], 'app_usage_time_min'),
            norm(user_data['message_sent_count'], 'message_sent_count'),
            norm(user_data['swipe_right_ratio'], 'swipe_right_ratio'),
            norm(user_data['likes_received'], 'likes_received'),
            norm(user_data['mutual_matches'], 'mutual_matches'),
            norm(user_data['emoji_usage_rate'], 'emoji_usage_rate')
        ]
        
        avg_radar_vals = [
            norm(avgs['app_usage_time_min'], 'app_usage_time_min'),
            norm(avgs['message_sent_count'], 'message_sent_count'),
            norm(avgs['swipe_right_ratio'], 'swipe_right_ratio'),
            norm(avgs['likes_received'], 'likes_received'),
            norm(avgs['mutual_matches'], 'mutual_matches'),
            norm(avgs['emoji_usage_rate'], 'emoji_usage_rate')
        ]
        
        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(r=user_radar_vals + [user_radar_vals[0]], theta=categories + [categories[0]], fill='toself', name=f'User #{user_id}'))
        fig_radar.add_trace(go.Scatterpolar(r=avg_radar_vals + [avg_radar_vals[0]], theta=categories + [categories[0]], fill='toself', name='Network Average'))
        fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])), showlegend=True, margin=dict(l=20, r=20, t=20, b=20), height=300)
        st.plotly_chart(fig_radar, use_container_width=True)

    st.markdown("---")
    
    # --- 3D NETWORK VISUALIZATION ---
    st.subheader("3D Network Connection Graph")
    st.write("Visualizing the user's local neighborhood generated by the Cosine Similarity Graph.")
    
    # 1. Get 1st degree connections
    edges_from_user = data.edge_index[1][data.edge_index[0] == user_id].cpu().numpy()
    edges_to_user = data.edge_index[0][data.edge_index[1] == user_id].cpu().numpy()
    
    connected_nodes = list(set(edges_from_user).union(set(edges_to_user)))
    
    if len(connected_nodes) == 0:
        st.info("This user has no direct connections greater than the similarity threshold.")
    else:
        st.write(f"Found **{len(connected_nodes)}** connected 1st-degree neighbors.")
        
        # Build strict local subgraph for performance
        # We include the user, and their neighbors.
        # We also include edges between the neighbors if they exist.
        subgraph_nodes = [user_id] + connected_nodes
        
        # Cap at 100 neighbors for visualization speed
        if len(subgraph_nodes) > 100:
            subgraph_nodes = subgraph_nodes[:100]
            
        subgraph_nodes_set = set(subgraph_nodes)
        
        # Find all edges where both nodes are in the subgraph
        all_src = data.edge_index[0].cpu().numpy()
        all_dst = data.edge_index[1].cpu().numpy()
        
        mask = np.isin(all_src, subgraph_nodes) & np.isin(all_dst, subgraph_nodes)
        sub_src = all_src[mask]
        sub_dst = all_dst[mask]
        
        # Create NetworkX graph
        G = nx.Graph()
        for node in subgraph_nodes:
            G.add_node(node, pred=preds[node])
            
        for s, d in zip(sub_src, sub_dst):
            G.add_edge(s, d)
            
        # Generate 3D layout using spring layout
        pos = nx.spring_layout(G, dim=3, seed=42)
        
        # Plotly preparation
        edge_x = []
        edge_y = []
        edge_z = []
        for edge in G.edges():
            x0, y0, z0 = pos[edge[0]]
            x1, y1, z1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
            edge_z.extend([z0, z1, None])
            
        edge_trace = go.Scatter3d(
            x=edge_x, y=edge_y, z=edge_z,
            line=dict(width=1, color='#888'),
            hoverinfo='none',
            mode='lines'
        )
        
        node_x = []
        node_y = []
        node_z = []
        node_colors = []
        node_texts = []
        node_sizes = []
        
        for node in G.nodes():
            x, y, z = pos[node]
            node_x.append(x)
            node_y.append(y)
            node_z.append(z)
            
            p_class = preds[node]
            if node == user_id:
                node_colors.append("blue") # Highlight central user
                node_sizes.append(15)
                node_texts.append(f"<b>TARGET USER #{node}</b><br>{class_names[p_class]}")
            else:
                if p_class == 0:
                    node_colors.append("green")
                elif p_class == 1:
                    node_colors.append("orange")
                else:
                    node_colors.append("red")
                node_sizes.append(8)
                node_texts.append(f"User #{node}<br>{class_names[p_class]}")
                
        node_trace = go.Scatter3d(
            x=node_x, y=node_y, z=node_z,
            mode='markers',
            hoverinfo='text',
            text=node_texts,
            marker=dict(
                showscale=False,
                color=node_colors,
                size=node_sizes,
                line=dict(width=2, color='#2F4F4F')
            )
        )
        
        fig_3d = go.Figure(data=[edge_trace, node_trace],
             layout=go.Layout(
                showlegend=False,
                hovermode='closest',
                margin=dict(b=0, l=0, r=0, t=0),
                scene=dict(
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    zaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                )
             ))
             
        st.plotly_chart(fig_3d, use_container_width=True)
        st.caption("🟢 Authentic | 🟠 Potentially Inauthentic | 🔴 Inauthentic | 🔵 Current Selected User")
