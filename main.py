import os
import argparse
from dotenv import load_dotenv
from google import genai
from google.genai import types

from call_function import call_function, available_functions
from prompts import system_prompt


def main():
    load_dotenv()

    api_key = os.environ.get("GEMINI_API_KEY")

    if api_key is None:
        raise RuntimeError("GEMINI_API_KEY not found in environment variables")

    parser = argparse.ArgumentParser(description="Chatbot")

    parser.add_argument(
        "user_prompt",
        type=str,
        help="User prompt"
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output"
    )

    args = parser.parse_args()

    client = genai.Client(api_key=api_key)

    messages: list[types.Content] = [
        types.Content(
            role="user",
            parts=[types.Part(text=args.user_prompt)]
        )
    ]

    if args.verbose:
        print(f"User prompt: {args.user_prompt}")

    for _ in range(20):

        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=messages,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                tools=[available_functions],
                temperature=0,
            ),
        )

        if response.usage_metadata is None:
            raise RuntimeError("No usage metadata returned from the API")

        if args.verbose:
            print(
                f"Prompt tokens: {response.usage_metadata.prompt_token_count}"
            )
            print(
                f"Response tokens: {response.usage_metadata.candidates_token_count}"
            )

       
        if response.candidates:
            for candidate in response.candidates:
                if candidate.content:
                    messages.append(candidate.content)

        
        if not response.function_calls:
            print("Final response:")
            print(response.text)
            return

        function_responses: list[types.Part] = []

        for function_call in response.function_calls:

            function_call_result = call_function(
                function_call,
                verbose=args.verbose
            )

            if not function_call_result.parts:
                raise Exception("No function response parts")

            function_response = (
                function_call_result.parts[0].function_response
            )

            if function_response is None:
                raise Exception("No function response")

            if function_response.response is None:
                raise Exception("No function response data")

            if args.verbose:
                print(f"-> {function_response.response}")

            function_responses.append(function_call_result.parts[0])

       
        messages.append(
            types.Content(
                role="user",
                parts=function_responses
            )
        )

    print("Error: Maximum iterations reached.")


if __name__ == "__main__":
    main()