from demo.youtube_function import *
import streamlit as st

handler = YoutubeHandler()

@st.cache_data
def youtube_video_get_all_infor(channel_id=None):
    channel_id = handler.extract_custom_username(channel_id)
    channel_id = handler.get_channel_id_by_custom_url(channel_id)

    list_video = handler.get_list_video_ids_from_channel(
        channel_id=channel_id)
    comment_dfs = pd.DataFrame()
    df_videos_info = pd.DataFrame()
    # list_video = list_video[0:5]
    progress_bar = st.progress(0)
    log_placeholder = st.empty()
    for i in range(len(list_video)):
        comment_df, df_video_info = handler.get_video_info(list_video[i])
        df_videos_info = pd.concat([df_videos_info, df_video_info], ignore_index=True)
        comment_dfs = pd.concat([comment_dfs, comment_df], ignore_index=True)
        progress_bar.progress(i+1)
        log_placeholder.write(f"---- Finish video {i + 1} / {len(list_video)} ----")
        # logging.info(f"---- Finish video {i + 1} / {len(list_video)} ----")
    df_videos_info.index += 1

    return comment_dfs, df_videos_info


def aggregate_metrics(df_all_video_info=None, comment_dfs=None):
    st.dataframe(df_all_video_info, height=None, width=None, use_container_width=True)

    pie_chart = handler.create_pie_chart(comment_dfs)
    if pie_chart is not None:
        st.pyplot(pie_chart)
    else:
        st.write("No data for draw PieChart")

    # Display top 5 most offensive videos
    thumbnail_df = df_all_video_info.sort_values(
        by='Hate_Percentage', ascending=False).head(5)

    thumbnail_url = handler.generate_thumbnail_urls(
        thumbnail_df['videoId'])

    thumbnail_df['img'] = thumbnail_url

    # Display table with thumbnails
    for idx, row in thumbnail_df.iterrows():
        col1, col2, col3 = st.columns(3)
        with col1:
            st.image(row['img'], use_column_width=True)
        with col2:
            st.write("Video Title: ", row['title'])
            st.write("Comment: ", row['commentCount'])
        with col3:
            st.write("Offensive: ", row['Offensive_Percentage'])
            st.write("Hate: ", row['Hate_Percentage'])

    return


def individual_video_analysis(df_all_video_info=None, comment_dfs=None):
    st.write("Individual Video Performance")

    videos = ['None'] + list(df_all_video_info['title'])

    video = st.selectbox(
        "Choose a video", videos, key='video_select_individual')

    if video != 'None':
        try:
            video_id = df_all_video_info[df_all_video_info['title']
                                         == video]['videoId'].iloc[0]
            df = comment_dfs[comment_dfs['video_id'] == video_id].reset_index(drop=True)

            styled_df = df.style.apply(handler.highlight_rows, axis=1)

            st.dataframe(styled_df)
        except IndexError:
            st.error("Error: Video ID not found in the DataFrame.")
        except Exception as e:
            if "videoNotFound" in str(e):
                st.error(
                    f"Error: The video with ID {video_id} could not be found.")
            else:
                raise e
