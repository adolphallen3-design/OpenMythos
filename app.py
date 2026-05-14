import streamlit as st
import torch
from open_mythos.main import OpenMythos, MythosConfig
from open_mythos.tokenizer import MythosTokenizer
from open_mythos.variants import mythos_1b

st.set_page_config(page_title="OpenMythos Web App", page_icon="🧬")

@st.cache_resource
def load_model_and_tokenizer(variant_name="demo"):
    if variant_name == "demo":
        cfg = MythosConfig(
            vocab_size=32000,
            dim=256,
            n_heads=8,
            n_kv_heads=2,
            max_seq_len=512,
            max_loop_iters=4,
            prelude_layers=1,
            coda_layers=1,
            attn_type="mla",
            kv_lora_rank=32,
            q_lora_rank=64,
            qk_rope_head_dim=16,
            qk_nope_head_dim=16,
            v_head_dim=16,
            n_experts=8,
            n_shared_experts=1,
            n_experts_per_tok=2,
            expert_dim=64,
            lora_rank=8,
        )
    else:
        # For actual deployment with more resources, you could use mythos_1b() etc.
        cfg = mythos_1b()

    model = OpenMythos(cfg)
    # Note: In a real app, you'd load pretrained weights here.
    # model.load_state_dict(torch.load("path_to_weights.pt"))
    model.eval()

    tokenizer = MythosTokenizer()
    return model, tokenizer

st.title("OpenMythos: Recurrent-Depth Transformer")
st.markdown("""
OpenMythos is an open-source, theoretical implementation of the Claude Mythos model.
It uses a **Recurrent-Depth Transformer (RDT)** architecture where layers are recycled
multiple times per forward pass.
""")

with st.sidebar:
    st.header("Settings")
    n_loops = st.slider("Recurrent Loops", min_value=1, max_value=32, value=4)
    max_new_tokens = st.slider("Max New Tokens", min_value=1, max_value=128, value=32)
    temperature = st.slider("Temperature", min_value=0.1, max_value=2.0, value=1.0)
    top_k = st.slider("Top-K", min_value=0, max_value=100, value=50)

model, tokenizer = load_model_and_tokenizer()

prompt = st.text_area("Enter your prompt:", "The future of AI is")

if st.button("Generate"):
    if prompt:
        with st.spinner("Generating..."):
            input_ids = torch.tensor([tokenizer.encode(prompt)])
            with torch.no_grad():
                output_ids = model.generate(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    n_loops=n_loops,
                    temperature=temperature,
                    top_k=top_k
                )

            response = tokenizer.decode(output_ids[0].tolist())
            st.subheader("Generated Output:")
            st.write(response)
    else:
        st.warning("Please enter a prompt.")

st.divider()
st.info("Note: This demo uses a randomly initialized model for architectural demonstration.")
