import streamlit as st
from RAG import upload_image, search_by_image, search_by_text
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Image RAG", page_icon=":)", layout="wide")
st.title("Image RAG — Search & Q&A")

tab1, tab2, tab3 = st.tabs(["Upload Images", "Search by Image", "Search by Text"])

# Tab 1: Upload 
with tab1:
    st.header("Upload an image")
    file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])
    name = st.text_input("Image name", placeholder="e.g. Blue Morpho Butterfly")
    desc = st.text_area("Description (optional)", placeholder="A vibrant blue butterfly...")

    if st.button("Upload & Index", disabled=not file):
        with st.spinner("Uploading and generating embedding..."):
            try:
                url = upload_image(file, name, desc)
                st.success("✅ Uploaded successfully!")
                st.image(url, width=300)
            except Exception as e:
                st.error(f"Error: {e}")

# Tab 2: Search by Image 
with tab2:
    st.header("Find similar images")
    query_file = st.file_uploader("Upload a query image", type=["jpg", "jpeg", "png", "webp"], key="search")
    top_k = st.slider("Number of results", 1, 10, 5)

    if st.button("Search", disabled=not query_file):
        with st.spinner("Searching..."):
            results = search_by_image(query_file, top_k)
            if results:
                cols = st.columns(3)
                for i, r in enumerate(results):
                    with cols[i % 3]:
                        st.image(r["public_url"], caption=r["name"])
                        st.caption(f"Similarity: {r['similarity']:.2%}")
            else:
                st.info("No results found.")

# ── Tab 3: Text Q&A Search ─────────────────────────────────
with tab3:
    st.header("Ask in plain text")
    query = st.text_input("Describe what you're looking for", placeholder="e.g. orange butterfly on a flower")
    top_k2 = st.slider("Number of results", 1, 10, 5, key="top_k2")

    if st.button("Search", disabled=not query, key="text_search"):
        with st.spinner("Searching..."):
            results = search_by_text(query, top_k2)
            if results:
                cols = st.columns(3)
                for i, r in enumerate(results):
                    with cols[i % 3]:
                        st.image(r["public_url"], caption=r["name"])
                        st.caption(f"Similarity: {r['similarity']:.2%}")
            else:
                st.info("No results found.")