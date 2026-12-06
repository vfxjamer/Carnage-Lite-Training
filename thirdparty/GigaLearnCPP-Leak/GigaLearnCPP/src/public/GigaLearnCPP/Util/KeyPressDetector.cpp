#include "KeyPressDetector.h"

#ifdef _MSC_VER
#include <conio.h>

char GGL::KeyPressDetector::GetPressedChar() {
	return _getch();
}

#else
#include <unistd.h>
#include <termios.h>

char GGL::KeyPressDetector::GetPressedChar() {
	// https://stackoverflow.com/questions/421860/capture-characters-from-standard-input-without-waiting-for-enter-to-be-pressed
	char buf = 0;
	struct termios old = { 0 };
	struct termios orig = { 0 };
	if (tcgetattr(0, &old) < 0)
		return 0;
	orig = old;
	old.c_lflag &= ~ICANON;
	old.c_lflag &= ~ECHO;
	old.c_cc[VMIN] = 1;
	old.c_cc[VTIME] = 0;
	if (tcsetattr(0, TCSANOW, &old) < 0)
		return 0;
	ssize_t n = read(0, &buf, 1);
	tcsetattr(0, TCSADRAIN, &orig);
	return (n > 0) ? buf : 0;
}

#endif