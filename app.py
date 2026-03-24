import streamlit as st
import pickle
import pandas as pd
import requests

# --- CẤU HÌNH API (Thay mã của bạn vào đây) ---
TMDB_API_KEY = "efd9480176d3694bf685bdd7ea4860cd"

def fetch_poster(movie_id):
    """Hàm lấy ảnh Poster an toàn, không lo sập app"""
    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={TMDB_API_KEY}&language=vi"
    try:
        response = requests.get(url, timeout=5)
        # Nếu API trả về lỗi (như sai Key), dòng này sẽ kích hoạt phần 'except'
        response.raise_for_status() 
        data = response.json()
        if data and data.get('poster_path'):
            return "https://image.tmdb.org/t/p/w500/" + data['poster_path']
    except Exception as e:
        # Nếu lỗi (mất mạng, sai Key), in ra terminal để bạn kiểm tra
        print(f"Lỗi lấy ảnh cho movieId {movie_id}: {e}")
    
    # Trả về ảnh mặc định nếu không lấy được ảnh thật
    return "https://via.placeholder.com/500x750?text=No+Poster"

def recommend_multi(movie_names):
    """Hàm suy diễn dựa trên nhiều phim cùng lúc"""
    # 1. Lấy vị trí (index) của tất cả phim đã chọn
    selected_indices = [movies[movies['title'] == name].index[0] for name in movie_names]
    
    # 2. Suy diễn (Reasoning): Cộng dồn các hàng tương đồng
    # AI sẽ tìm 'điểm chung' của các phim này
    combined_similarity = sum(similarity[idx] for idx in selected_indices)
    
    # 3. Sắp xếp điểm tương đồng từ cao xuống thấp
    movie_list = sorted(list(enumerate(combined_similarity)), reverse=True, key=lambda x: x[1])
    
    rec_names = []
    rec_posters = []
    count = 0
    for i in movie_list:
        movie_title = movies.iloc[i[0]].title
        # Không gợi ý lại những phim người dùng đã chọn
        if movie_title not in movie_names:
            movie_id = movies.iloc[i[0]].movie_id
            rec_names.append(movie_title)
            rec_posters.append(fetch_poster(movie_id))
            count += 1
        if count == 5: break # Lấy top 5 phim
            
    return rec_names, rec_posters

# --- GIAO DIỆN CHÍNH (ACTION) ---
st.set_page_config(page_title="Hệ Thống Gợi Ý Phim", layout="wide")
st.title("🎬 Hệ Thống Gợi Ý Phim - Movie Recommendation")

# Load tri thức AI
try:
    movies_dict = pickle.load(open('movie_list.pkl', 'rb'))
    movies = pd.DataFrame(movies_dict)
    similarity = pickle.load(open('similarity.pkl', 'rb'))

    # Thay Selectbox bằng Multiselect để chọn được nhiều phim
    selected_movies = st.multiselect(
        'Chọn từ 1 đến 5 bộ phim bạn thích nhất:',
        movies['title'].values,
        max_selections=5
    )

    if st.button('Phân tích sở thích và Gợi ý ✨'):
        if not selected_movies:
            st.warning("Vui lòng chọn ít nhất một bộ phim!")
        else:
            with st.spinner('AI đang tìm điểm chung giữa các phim...'):
                names, posters = recommend_multi(selected_movies)
                
                st.subheader(f"Dựa trên {len(selected_movies)} phim bạn chọn, đây là gợi ý từ AI:")
                cols = st.columns(5)
                for i in range(len(names)):
                    with cols[i]:
                        st.image(posters[i])
                        st.info(f"**{names[i]}**")
except Exception as e:
    st.error(f"Lỗi hệ thống: {e}. Hãy đảm bảo bạn đã chạy file train thành công!")