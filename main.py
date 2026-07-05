from function import *

channel_id = st.sidebar.text_input("Enter Channel URL")
# channel_id = "https://www.youtube.com/@XiaoLinTVGaming"
add_sidebar = st.sidebar.selectbox(
    'Aggregate or Individual Video',
    ('Aggregate Metrics', 'Individual Video Analysis'),
    index=None,
    placeholder="Select contact method ..."
)
st.sidebar.write(f"You select {add_sidebar}")

if __name__ == "__main__":

    title_text = "YouTube Comment Analysis"
    st.title(f"{title_text}")

    if channel_id:
        comment_dfs, df_all_video_info = youtube_video_get_all_infor(channel_id=channel_id)

        if add_sidebar:
            if add_sidebar == 'Aggregate Metrics':

                aggregate_metrics(df_all_video_info, comment_dfs)

            elif add_sidebar == 'Individual Video Analysis':

                individual_video_analysis(df_all_video_info, comment_dfs)
